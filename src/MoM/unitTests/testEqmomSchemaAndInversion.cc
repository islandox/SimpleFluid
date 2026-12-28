/** @file testEqmomSchemaAndInversion.cc
 * @brief Sectional mass coordinates, continuous reconstruction and canonical stock reconciliation.
 */
#include "MoM/quadratures/EqmomBetaReduction.hh"
#include "MoM/quadratures/EqmomQuadrature.hh"
#include "MoM/quadratures/QbmmMoments.hh"
#include "MoM/quadratures/details/EqmomCenteredInversion.hh"
#include "MoM/quadratures/details/EqmomSegmentCoordinate.hh"
#include "MoM/unitTests/EqmomCoordinateFixtures.hh"
#include "utils/CompensatedSum.hh"

#include <boost/math/special_functions/beta.hpp>
#include <boost/multiprecision/cpp_int.hpp>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <limits>
#include <memory>
#include <numbers>
#include <ranges>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace SimpleFluid::Reacting
{
namespace
{
using Kernel = EqmomKernelKind;
using Status = EqmomInversionStatus;
using Lower = EqmomLowerBoundaryPolicy;
using Upper = EqmomUpperBoundaryPolicy;
using Sum = SimpleFluid::detail::CompensatedSum<double>;
constexpr double infinity = std::numeric_limits<double>::infinity();
constexpr double epsilon = std::numeric_limits<double>::epsilon();
constexpr EqmomClosureVersions centered_versions{.inversion = EqmomInversionVersion::StrictCentered};

struct PhaseBinding
{
    enum class Role
    {
        DispersedGas,
        BulkGas
    };
    Role role = Role::DispersedGas;
    std::string identity = "bubbles";
};

std::shared_ptr<const SpeciesCatalog> make_catalog()
{
    const std::vector phases{SpeciesPhase::Dispersed};
    return std::make_shared<const SpeciesCatalog>(
        std::vector<SpeciesDefinition>{{7, "A", 1., {{"X", 1}}, phases}, {3, "B", 2., {{"Y", 1}}, phases}});
}

EqmomSegmentSpec beta(double lo, double hi, std::uint32_t n, std::uint32_t q)
{
    return {lo, hi, Kernel::Beta, n, q, 11};
}

EqmomSegmentSpec tail(double lo, std::uint32_t n, std::uint32_t q)
{
    return {lo, infinity, Kernel::ShiftedGamma, n, q, 22};
}

EqmomPopulationSchema family(std::vector<EqmomSegmentSpec> specs, double scale = 1., Lower lower = Lower::OpenZero,
    EqmomClosureVersions versions = {})
{
    const auto catalog = make_catalog();
    const auto upper =
        !specs.empty() && std::isfinite(specs.back().upper_mass_kg) ? Upper::FiniteOutletRequired : Upper::Unbounded;
    return {catalog, catalog->fingerprint(), "bubbles", PhaseBinding{}, scale, {{7, 1.}, {3, 0.}}, std::move(specs),
        lower, upper, versions};
}

// A has molar mass 1 kg/mol and is the family's only constituent.
std::array<double, 2> moles(double mass_kg)
{
    return {mass_kg, 0.};
}

void expect_relative(double observed, double expected, double relative = 256 * epsilon)
{
    EXPECT_NEAR(observed, expected, std::abs(expected) * relative);
}

void expect_block(std::span<const double> observed, std::span<const double> expected, double relative = 256 * epsilon)
{
    ASSERT_EQ(observed.size(), expected.size());
    for (std::size_t k = 0; k < expected.size(); ++k)
    {
        SCOPED_TRACE(k);
        expect_relative(observed[k], expected[k], relative);
    }
}

struct Population
{
    double count, mean;
};

// The beta integral gives (alpha)_k/(alpha+beta)_k; the gamma integral gives s^k (alpha)_k.
// width=0 is the atomic limit. Accumulate each analytical component before summing the mixture.
std::vector<double> analytical_moments(
    Kernel kernel, std::initializer_list<Population> components, double width, std::size_t orders = 5)
{
    std::vector<Sum> accumulated(orders);
    for (const auto [count, mean] : components)
    {
        double moment = count;
        for (std::size_t k = 0; k < orders; ++k)
        {
            accumulated[k] += moment;
            const double factor = std::fma(static_cast<double>(k), width, mean);
            const double denominator = kernel == Kernel::Beta ? std::fma(static_cast<double>(k), width, 1.) : 1.;
            moment *= factor / denominator;
        }
    }
    std::vector<double> result;
    for (const auto& sum : accumulated)
        result.push_back(sum.value());
    return result;
}

void append(EqmomExpandedMoments& expanded, const std::vector<double>& block)
{
    expanded.moments.insert(expanded.moments.end(), block.begin(), block.end());
}

TEST(EqmomSchemaTest, CanonicalV2BytesAndFingerprint)
{
    auto shifted = tail(2, 2, 3);
    shifted.coordinate = EqmomCoordinateKind::CubeRootPhysicalMass;
    const auto schema = family({beta(0, 2, 1, 2), shifted}, .5);
    constexpr char expected[] =
        "45514d4f4d02000000"                                                               // Magic and revision.
        "6daf5b00568f4ab10700000000000000627562626c6573"                                   // Catalog and family name.
        "000000000000e03f020000000000000007000000000000000000f03f030000000000000000000000" // Scale and fractions.
        "00000000000000000200000002000000020000000200000000000000" // Boundaries, versions, and segment count.
        "000000000000000000000000000000400000000001000000020000000b00000000000000"  // Beta.
        "0000000000000040000000000000f07f0100000002000000030000001600000001000000"; // Shifted Gamma.
    constexpr char hex[] = "0123456789abcdef";
    std::string actual;
    for (const auto byte : schema.canonical_bytes())
    {
        const auto value = std::to_integer<unsigned>(byte);
        actual += hex[value >> 4];
        actual += hex[value & 15];
    }
    EXPECT_EQ(actual, expected);
    EXPECT_EQ(schema.fingerprint(), 0x186552cc7fa79449ULL);
    EXPECT_EQ(schema.segment_coordinate(0), EqmomCoordinateKind::PhysicalMass);
    EXPECT_EQ(schema.segment_coordinate(1), EqmomCoordinateKind::CubeRootPhysicalMass);
    EXPECT_EQ(schema.segment_mass_moment_order(0), 1u);
    EXPECT_EQ(schema.segment_mass_moment_order(1), 3u);
    expect_relative(schema.segment_coordinate_width(1), std::cbrt(.5));
    expect_relative(schema.segment_physical_scale_kg(1), .5);
    const auto versions = schema.closure_versions();
    EXPECT_EQ(versions.inversion, EqmomInversionVersion::LegacyContinuation);
    EXPECT_EQ(versions.quadrature, EqmomQuadratureVersion::Gaussian);
    EXPECT_EQ(versions.packing, EqmomPackingVersion::CompactShape);
}

TEST(EqmomSchemaTest, CenteredInversionVersionIsBoundInRevisionTwoBytes)
{
    using enum EqmomCoordinateKind;
    const auto legacy = family({beta(0, 2, 1, 2), tail(2, 2, 3)}, .5);
    constexpr std::array coordinates{PhysicalMass, CubeRootPhysicalMass};
    const auto v2 = eqmom_test::with_coordinates(legacy, coordinates);
    const auto v3 = eqmom_test::with_coordinates(v2, coordinates, centered_versions);
    const auto copy = eqmom_test::with_coordinates(v3, coordinates);
    ASSERT_EQ(v2.canonical_bytes().size(), v3.canonical_bytes().size());
    EXPECT_EQ(std::to_integer<unsigned>(v3.canonical_bytes()[5]), 2u);
    EXPECT_EQ(std::ranges::count_if(std::views::iota(std::size_t{0}, v2.canonical_bytes().size()),
                  [&](std::size_t i) { return v2.canonical_bytes()[i] != v3.canonical_bytes()[i]; }),
        1);
    EXPECT_EQ(v3.fingerprint(), 0x5ada16cade896af8ULL);
    EXPECT_EQ(copy.fingerprint(), v3.fingerprint());
    EXPECT_EQ(copy.closure_versions().inversion, EqmomInversionVersion::StrictCentered);
    for (const auto invalid : {EqmomClosureVersions{.inversion = static_cast<EqmomInversionVersion>(1)},
             EqmomClosureVersions{.inversion = static_cast<EqmomInversionVersion>(4)},
             EqmomClosureVersions{.inversion = EqmomInversionVersion::StrictCentered,
                 .quadrature = static_cast<EqmomQuadratureVersion>(3)},
             EqmomClosureVersions{
                 .inversion = EqmomInversionVersion::StrictCentered, .packing = static_cast<EqmomPackingVersion>(3)}})
        EXPECT_THROW((void) eqmom_test::with_coordinates(v2, coordinates, invalid), std::invalid_argument);
}

TEST(EqmomSchemaTest, SharedCoordinatesPreserveCutIncidencesAndScale)
{
    using eqmom_coordinate_detail::EqmomSegmentCoordinate;
    for (const int exponent : {-900, 0, 900})
    {
        SCOPED_TRACE(exponent);
        const double kg = std::scalbn(1., exponent);
        const double cut = 3 * kg;
        const auto schema = family({beta(kg, cut, 1, 2), tail(cut, 2, 3)}, 4 * kg, Lower::ClosedPhysicalMinimum);
        const EqmomSegmentCoordinate bounded{schema, 0}, tail_coordinate{schema, 1};

        EXPECT_EQ(bounded.local_to_physical_mass_kg(0), kg);
        EXPECT_EQ(bounded.local_to_physical_mass_kg(1), cut);
        EXPECT_EQ(tail_coordinate.local_to_physical_mass_kg(0), cut);
        EXPECT_EQ(bounded.physical_mass_kg_to_local(kg), 0.);
        EXPECT_EQ(bounded.physical_mass_kg_to_local(cut), 1.);
        EXPECT_EQ(tail_coordinate.physical_mass_kg_to_local(cut), 0.);

        const double below = std::nextafter(cut, kg);
        const double above = std::nextafter(cut, infinity);
        EXPECT_EQ(schema.owning_segment(below), 0u);
        EXPECT_EQ(schema.owning_segment(above), 1u);
        const double left = bounded.physical_mass_kg_to_local(below);
        const double right = tail_coordinate.physical_mass_kg_to_local(above);
        ASSERT_LT(left, 1.);
        ASSERT_GT(right, 0.);
        const double below_round_trip = bounded.local_to_physical_mass_kg(left);
        const double above_round_trip = tail_coordinate.local_to_physical_mass_kg(right);
        EXPECT_LT(below_round_trip, cut);
        EXPECT_GT(above_round_trip, cut);
        expect_relative(below_round_trip, below);
        expect_relative(above_round_trip, above);
        expect_relative(bounded.physical_mass_kg_to_local(1.5 * kg), .25);
        expect_relative(bounded.local_to_physical_mass_kg(.25), 1.5 * kg);
        expect_relative(tail_coordinate.physical_mass_kg_to_local(11 * kg), 2.);
        expect_relative(tail_coordinate.local_to_physical_mass_kg(2), 11 * kg);
    }
}

TEST(EqmomSchemaTest, SharedMassContractionMatchesIndependentPhysicalAtoms)
{
    using eqmom_coordinate_detail::EqmomSegmentCoordinate;
    for (const int exponent : {-900, 0, 900})
    {
        SCOPED_TRACE(exponent);
        const double kg = std::scalbn(1., exponent);
        const auto schema = family({beta(kg, 3 * kg, 1, 2), tail(3 * kg, 2, 3)}, 4 * kg, Lower::ClosedPhysicalMinimum);
        const auto beta_moments = analytical_moments(Kernel::Beta, {{2., .25}, {3., .75}}, 0., 3);
        const auto tail_moments = analytical_moments(Kernel::ShiftedGamma, {{4., .25}, {1., 2.}}, 0.);
        // The atoms have masses (1.5, 2.5) kg and (4, 11) kg in the reference units.
        const double beta_mass = (2 * 1.5 + 3 * 2.5) * kg;
        const double tail_mass = (4 * 4. + 11.) * kg;
        const EqmomSegmentCoordinate bounded{schema, 0}, tail_coordinate{schema, 1};
        expect_relative(bounded.segment_mass_kg(beta_moments), beta_mass);
        expect_relative(tail_coordinate.segment_mass_kg(tail_moments), tail_mass);

        const int mass_units = eqmom_coordinate_detail::mass_unit_exponent(schema);
        Sum scaled;
        bounded.append_mass_to(scaled, beta_moments, mass_units);
        tail_coordinate.append_mass_to(scaled, tail_moments, mass_units);
        expect_relative(std::scalbn(scaled.value(), mass_units), beta_mass + tail_mass);
    }
}

TEST(EqmomSchemaTest, SharedMassContractionRoundsTheTotalAtTheSubnormalBoundary)
{
    constexpr double lower = std::numeric_limits<double>::min();
    constexpr double count = 0x1p-53;
    const auto schema = family({beta(lower, 3 * lower, 1, 2)}, lower, Lower::ClosedPhysicalMinimum);
    const std::array moments{count, count / 2, count / 4};
    // Each affine contribution is half a subnormal unit. The physical atom
    // at the midpoint has a representable total mass of count * (2 * lower).
    const double expected = count * (2 * lower);
    const auto coordinate = eqmom_coordinate_detail::EqmomSegmentCoordinate{schema, 0};
    ASSERT_GT(expected, 0.);
    expect_relative(coordinate.segment_mass_kg(moments) / expected, 1.);
}

TEST(EqmomPackingTest, NativeMassResidualRetainsTheSpeciesProductCorrection)
{
    constexpr double increment = 0x1p-52;
    constexpr double reference = 1 + 2 * increment;
    const auto catalog = std::make_shared<const SpeciesCatalog>(
        std::vector<SpeciesDefinition>{{7, "A", 1 + increment, {{"X", 1}}, {SpeciesPhase::Dispersed}}});
    const EqmomPopulationSchema schema{catalog, catalog->fingerprint(), "bubbles", PhaseBinding{}, 1.75, {{7, 1.}},
        {tail(reference, 1, 2)}, Lower::ClosedPhysicalMinimum};
    const std::array stock{1 + increment};
    const int units = eqmom_coordinate_detail::mass_unit_exponent(schema);
    // (1 + increment)^2 - (1 + 2 * increment) = increment^2. The rounded
    // kg product already lost the term this residual is meant to preserve.
    const auto residual = eqmom_coordinate_detail::native_mass_above_reference(schema, stock, 1., reference, units);
    expect_relative(std::scalbn(residual.value(), units), increment * increment);
}

TEST(EqmomSchemaTest, SingleAndHeterogeneousLayoutsExposeMomentAndSampleOffsets)
{
    for (const auto& single : {family({beta(0, 2, 1, 2)}), family({tail(0, 2, 4)})})
    {
        EXPECT_EQ(single.moment_offset(0), 0u);
        EXPECT_EQ(single.sample_offset(0), 0u);
        EXPECT_EQ(single.total_moment_width(), single.moment_width(0));
        EXPECT_EQ(single.extra_scalar_count(), single.moment_width(0) - 2);
        EXPECT_EQ(
            single.max_quadrature_points(), single.segments()[0].primary_nodes * single.segments()[0].quadrature_order);
    }
    const auto pair = family({beta(0, 2, 1, 2), tail(2, 2, 3)});
    EXPECT_EQ(pair.total_moment_width(), 8u);
    EXPECT_EQ(pair.max_quadrature_points(), 8u);
    const std::vector specs{beta(0, 2, 1, 2), beta(2, 5, 2, 5), tail(5, 1, 4)};
    const auto schema = family(specs, 0.5);
    EXPECT_EQ(schema.moment_offset(1), 3u);
    EXPECT_EQ(schema.moment_offset(2), 8u);
    EXPECT_EQ(schema.sample_offset(1), 2u);
    EXPECT_EQ(schema.sample_offset(2), 12u);
    EXPECT_EQ(schema.total_moment_width(), 11u);
    EXPECT_EQ(schema.extra_scalar_count(), 9u);
    EXPECT_EQ(schema.max_quadrature_points(), 16u);
    expect_relative(schema.segment_physical_scale_kg(1), 3.);
    expect_relative(schema.segment_physical_scale_kg(2), 0.5);
    EXPECT_FALSE(schema.owning_segment(0).has_value());
    EXPECT_EQ(schema.owning_segment(2), 1u);
    EXPECT_EQ(schema.owning_segment(5), 2u);
    const auto same = family(specs, 0.5);
    ASSERT_FALSE(schema.canonical_bytes().empty());
    EXPECT_TRUE(std::ranges::equal(schema.canonical_bytes(), same.canonical_bytes()));
    EXPECT_EQ(schema.fingerprint(), same.fingerprint());
    auto negative_zero = specs;
    negative_zero[0].lower_mass_kg = -0.;
    EXPECT_TRUE(std::ranges::equal(schema.canonical_bytes(), family(negative_zero, 0.5).canonical_bytes()));
    for (int change = 0; change < 4; ++change)
    {
        auto different = specs;
        if (change == 0)
            different[1].law_regime_tag++;
        if (change == 1)
            different[1].quadrature_order++;
        if (change == 2)
            different[1].primary_nodes = 1;
        if (change == 3)
            different[1].upper_mass_kg = different[2].lower_mass_kg = 6.;
        const auto updated = family(different, 0.5);
        EXPECT_FALSE(std::ranges::equal(schema.canonical_bytes(), updated.canonical_bytes()));
        EXPECT_NE(schema.fingerprint(), updated.fingerprint());
    }
}

TEST(EqmomSchemaTest, RejectsUnsupportedLayoutsBoundariesAndUnrepresentableScales)
{
    EXPECT_THROW(family({}), std::invalid_argument);
    for (const auto invalid : {beta(0, 1, 0, 2), beta(0, 1, 3, 4), beta(0, 1, 2, 2), tail(0, 1, 1),
             tail(0, 2, std::numeric_limits<std::uint32_t>::max()), beta(-1, 2, 1, 2), beta(1, 1, 1, 2),
             beta(1, 0, 1, 2), beta(0, infinity, 1, 2), beta(0, std::numeric_limits<double>::quiet_NaN(), 1, 2)})
        EXPECT_THROW(family({invalid}), std::invalid_argument);
    EXPECT_THROW(family({beta(0, 1, 1, 2), tail(2, 1, 2)}), std::invalid_argument);
    EXPECT_THROW(family({beta(0, 2, 1, 2), tail(1, 1, 2)}), std::invalid_argument);
    auto invalid_kernel = beta(0, 1, 1, 2);
    invalid_kernel.kernel = Kernel::ShiftedGamma;
    EXPECT_THROW(family({invalid_kernel, tail(1, 1, 2)}), std::invalid_argument);
    EXPECT_THROW(family({tail(0, 1, 2)}, 1., Lower::ClosedPhysicalMinimum), std::invalid_argument);
    for (double invalid : {0., -1., infinity})
        EXPECT_THROW(family({tail(0, 1, 2)}, invalid), std::invalid_argument);
}

TEST(EqmomSchemaTest, OwnsSeparateStorageForMovedSegmentSpecifications)
{
    std::vector specs{beta(0, 1, 1, 2)};
    // Save the address as an integer. The moved input storage need not outlive construction.
    const auto input_address = reinterpret_cast<std::uintptr_t>(specs.data());
    const auto schema = family(std::move(specs));
    EXPECT_NE(reinterpret_cast<std::uintptr_t>(schema.segments().data()), input_address);
    EXPECT_EQ(schema.segments().front().quadrature_order, 2u);
}

TEST(EqmomSchemaTest, ChecksNamedGasCatalogAndCompositionForPositiveAndSignedStock)
{
    const auto catalog = make_catalog();
    const auto construct = [&](std::vector<EqmomMassFraction> fractions, PhaseBinding phase, std::uint64_t fingerprint)
    {
        return EqmomPopulationSchema(catalog, fingerprint, "bubbles", phase, 2., std::move(fractions), {tail(0, 1, 2)});
    };
    const auto id = catalog->fingerprint();
    const std::vector<EqmomMassFraction> composition{{7, 0.25}, {3, 0.75}};
    EXPECT_THROW(construct(composition, {PhaseBinding::Role::BulkGas, "bubbles"}, id), std::invalid_argument);
    EXPECT_THROW(construct(composition, {PhaseBinding::Role::DispersedGas, "other"}, id), std::invalid_argument);
    EXPECT_THROW(construct(composition, {}, id ^ 1), std::invalid_argument);
    EXPECT_THROW(construct({{3, .75}, {7, .25}}, {}, id), std::invalid_argument);
    EXPECT_THROW(construct({{7, .25}}, {}, id), std::invalid_argument);
    EXPECT_THROW(construct({{7, -.1}, {3, 1.1}}, {}, id), std::invalid_argument);
    EXPECT_THROW(construct({{7, .25}, {3, .25}}, {}, id), std::invalid_argument);
    const auto schema = construct(composition, {}, id);
    expect_relative(schema.mixture_molar_mass_kg_per_mol(), 1.6);
    const std::array native{2., 3.};
    expect_relative(schema.scaled_mass(native), 4.);
    expect_relative(schema.scaled_mass_change(std::array{-2., -3.}), -4.);
    expect_block(schema.species_moles(4.), native);
    EXPECT_THROW((void) schema.scaled_mass_change(std::array{2., -3.}), std::invalid_argument);
    EXPECT_THROW((void) schema.scaled_mass(std::array{2., 3.5}), std::invalid_argument);
    auto inert_b = family({tail(0, 1, 2)});
    EXPECT_THROW((void) inert_b.scaled_mass(std::array{1., 0x1p-800}), std::invalid_argument);
}

TEST(EqmomInversionTest, ThreeMomentFormulasRecoverBothKernelsAtThreeStockScales)
{
    const auto schema = family({beta(0, 2, 1, 2), tail(2, 1, 2)}, 4.);
    for (double count : {0x1p-700, 1., 0x1p700})
    {
        // Beta(2,3) has mean 2/5 and variance 1/25. Gamma(3,1/2) has mean 3/2 and variance 3/4.
        const EqmomExpandedMoments extended{{count, .4 * count, .2 * count, count, 1.5 * count, 3. * count}};
        const auto inversion = invert_eqmom_moments(schema, extended);
        ASSERT_TRUE(inversion.valid());
        ASSERT_EQ(inversion.segments.size(), 2u);
        for (std::size_t r = 0; r < 2; ++r)
        {
            const auto& segment = inversion.segments[r];
            ASSERT_EQ(segment.status, Status::OneKernel);
            ASSERT_EQ(segment.active_components, 1u);
            const auto& component = segment.components.front();
            expect_relative(component.weight, count);
            expect_relative(component.local_mean, r == 0 ? .4 : 1.5);
            expect_relative(component.physical_mean_kg, r == 0 ? .8 : 8.);
            expect_relative(component.width, r == 0 ? .2 : .5);
        }
    }
}

void check_secondary(
    const EqmomPopulationSchema& schema, const EqmomExpandedMoments& expanded, const EqmomFamilyInversion& inversion)
{
    const auto rule = build_eqmom_quadrature(schema, expanded, inversion);
    ASSERT_EQ(rule.segment_offsets.size(), schema.segments().size() + 1);
    ASSERT_EQ(rule.segment_offsets.front(), 0u);
    ASSERT_EQ(rule.segment_offsets.back(), rule.points.size());
    EXPECT_LE(rule.points.size(), schema.max_quadrature_points());
    for (std::size_t r = 0; r < schema.segments().size(); ++r)
    {
        SCOPED_TRACE(r);
        const auto& spec = schema.segments()[r];
        const auto& inv = inversion.segments[r];
        const auto points = rule.segment(r);
        std::vector<Sum> integrated(schema.moment_width(r));
        for (std::size_t c = 0; c < inv.active_components; ++c)
        {
            const auto& component = inv.components[c];
            const bool atom = component.width <= 0.;
            const auto expectation = analytical_moments(spec.kernel, {{component.weight, component.local_mean}},
                component.width, atom ? schema.moment_width(r) : 2 * spec.quadrature_order);
            std::vector<Sum> component_integrals(expectation.size());
            std::size_t sample_count = 0;
            for (const auto& pt : points)
            {
                if (pt.primary_component_index != c)
                    continue;
                ++sample_count;
                EXPECT_EQ(pt.segment_index, r);
                EXPECT_EQ(pt.is_dirac, atom);
                EXPECT_GT(pt.weight, 0.);
                EXPECT_EQ(schema.owning_segment(pt.physical_mass_kg), r);
                expect_relative(pt.physical_mass_kg,
                    std::fma(schema.segment_physical_scale_kg(r), pt.local_coordinate, spec.lower_mass_kg));
                if (!atom)
                {
                    EXPECT_GT(pt.local_coordinate, 0.);
                    if (spec.kernel == Kernel::Beta)
                        EXPECT_LT(pt.local_coordinate, 1.);
                }
                double term = pt.weight;
                for (std::size_t k = 0; k < expectation.size(); ++k)
                {
                    component_integrals[k] += term;
                    if (k < integrated.size())
                        integrated[k] += term;
                    term *= pt.local_coordinate;
                }
            }
            EXPECT_EQ(sample_count, atom ? 1u : spec.quadrature_order);
            for (std::size_t k = 0; k < expectation.size(); ++k)
                expect_relative(component_integrals[k].value(), expectation[k], 1024 * epsilon);
        }
        const auto expected = expanded.segment(schema, r);
        for (std::size_t k = 0; k < integrated.size(); ++k)
            expect_relative(integrated[k].value(), expected[k], 1024 * epsilon);
    }
}

TEST(EqmomInversionTest, FiveMomentsIdentifySeparatedAndCloseAsymmetricMixturesAtMinimumAndHigherQuadratureOrder)
{
    for (const bool close : {false, true})
    {
        const double first_count = close ? .25 : .375;
        const double beta_low = close ? .40625 : .25, beta_high = close ? .46875 : .75;
        const double gamma_low = close ? .875 : .5, gamma_high = close ? 1. : 2.;
        const double beta_width = close ? .03125 : .125, gamma_width = close ? .0625 : .125;
        EqmomExpandedMoments expanded;
        append(expanded,
            analytical_moments(Kernel::Beta, {{first_count, beta_low}, {1. - first_count, beta_high}}, beta_width));
        append(expanded, analytical_moments(Kernel::ShiftedGamma,
                             {{first_count, gamma_low}, {1. - first_count, gamma_high}}, gamma_width));
        for (const std::uint32_t order : {3u, 7u})
        {
            SCOPED_TRACE(::testing::Message() << "close " << close << " order " << order);
            const auto schema = family({beta(0, 2, 2, order), tail(2, 2, order)}, 4.);
            const auto inversion = invert_eqmom_moments(schema, expanded);
            ASSERT_EQ(inversion.segments.size(), 2u);
            for (std::size_t r = 0; r < 2; ++r)
            {
                SCOPED_TRACE(r);
                const auto& segment = inversion.segments[r];
                ASSERT_EQ(segment.status, Status::TwoKernels);
                ASSERT_EQ(segment.active_components, 2u);
                auto storage = segment.components;
                auto components = std::span{storage}.first(segment.active_components);
                std::ranges::sort(components, {}, &EqmomPrimaryComponent::local_mean);
                const double lo = r == 0 ? beta_low : gamma_low, hi = r == 0 ? beta_high : gamma_high;
                // Conditioning of the fourth-moment inversion deteriorates with the separation of the means.
                const double forward_tolerance = 1024 * epsilon * std::pow(hi / (hi - lo), 4);
                expect_relative(components[0].weight, first_count, forward_tolerance);
                expect_relative(components[1].weight, 1. - first_count, forward_tolerance);
                expect_relative(components[0].local_mean, lo, forward_tolerance);
                expect_relative(components[1].local_mean, hi, forward_tolerance);
                for (const auto& component : components)
                    expect_relative(component.width, r == 0 ? beta_width : gamma_width, forward_tolerance);
            }
            check_secondary(schema, expanded, inversion);
        }
    }
}

TEST(EqmomInversionTest, EmptyQuadratureSegmentsKeepOffsetsAndRejectHiddenMoments)
{
    const auto schema = family({beta(0, 1, 1, 4), beta(1, 2, 1, 5), beta(2, 3, 1, 3), tail(3, 1, 6)});
    EqmomExpandedMoments raw{{0., -0., 0., 2., 0., 0., 0., 0., 0.}};
    append(raw, analytical_moments(Kernel::ShiftedGamma, {{1., .5}}, .125, 3));
    auto inversion = invert_eqmom_moments(schema, raw);
    ASSERT_TRUE(inversion.valid());
    const auto rule = build_eqmom_quadrature(schema, raw, inversion);
    EXPECT_EQ(rule.segment_offsets, (std::vector<std::size_t>{0, 0, 1, 1, 7}));
    for (const auto r : {0u, 2u})
    {
        EXPECT_TRUE(rule.segment(r).empty());
        EXPECT_EQ(rule.relative_moment_errors[r], (std::array<double, 5>{}));
        EXPECT_EQ(rule.relative_mass_errors[r], 0.);
    }
    check_secondary(schema, raw, inversion);
    for (double bad :
        {std::numeric_limits<double>::denorm_min(), -1., infinity, std::numeric_limits<double>::quiet_NaN()})
    {
        auto forged = raw;
        forged.segment(schema, 2)[2] = bad;
        EXPECT_THROW((void) build_eqmom_quadrature(schema, forged, inversion), std::invalid_argument);
    }
    inversion.segments[0].active_components = std::numeric_limits<std::size_t>::max();
    EXPECT_THROW((void) build_eqmom_quadrature(schema, raw, inversion), std::invalid_argument);
}

TEST(EqmomInversionTest, SecondaryQuadratureHandlesMixedOrdersUpToTheSchemaLimit)
{
    constexpr auto maximum = EqmomPopulationSchema::max_quadrature_order;
    const auto schema = family({beta(0, 1, 1, maximum), beta(1, 2, 1, 2), tail(2, 1, maximum)});
    EqmomExpandedMoments expanded;
    append(expanded, analytical_moments(Kernel::Beta, {{1., .5}}, .5, 3));
    append(expanded, analytical_moments(Kernel::Beta, {{.5, .25}}, .125, 3));
    append(expanded, analytical_moments(Kernel::ShiftedGamma, {{2., .5}}, .125, 3));
    const auto inversion = invert_eqmom_moments(schema, expanded);
    ASSERT_TRUE(inversion.valid());
    for (const auto& segment : inversion.segments)
        ASSERT_EQ(segment.status, Status::OneKernel);
    check_secondary(schema, expanded, inversion);
}

TEST(EqmomInversionTest, SecondaryQuadratureRejectsOversizedOrderAfterSchemaValidation)
{
    auto schema = family({beta(0, 1, 1, 2)});
    const EqmomExpandedMoments expanded{analytical_moments(Kernel::Beta, {{1., .5}}, .5, 3)};
    const auto inversion = invert_eqmom_moments(schema, expanded);
    ASSERT_TRUE(inversion.valid());
    ASSERT_EQ(inversion.segments.front().status, Status::OneKernel);

    // Inject an invalid order into the live non-const schema to exercise the scratch bound.
    auto& spec = const_cast<EqmomSegmentSpec&>(schema.segments().front());
    spec.quadrature_order = EqmomPopulationSchema::max_quadrature_order + 1;
    try
    {
        (void) build_eqmom_quadrature(schema, expanded, inversion);
        FAIL() << "Oversized secondary quadrature order was accepted.";
    }
    catch (const std::invalid_argument& error)
    {
        EXPECT_STREQ(error.what(), "Invalid EQMOM secondary quadrature order.");
    }
}

TEST(EqmomInversionTest, SecondaryQuadratureResolvesSmallPositiveBetaAndGammaShapeParameters)
{
    // Beta(1/64,1/64) has integrable singularities at both ends. The Gamma shape is 2^-30.
    const auto schema = family({beta(0, 1, 1, 5), tail(1, 1, 5)});
    EqmomExpandedMoments expanded;
    append(expanded, analytical_moments(Kernel::Beta, {{1., .5}}, 32., 3));
    append(expanded, analytical_moments(Kernel::ShiftedGamma, {{1., 0x1p-28}}, 4., 3));
    const auto inversion = invert_eqmom_moments(schema, expanded);
    ASSERT_TRUE(inversion.valid());
    for (const auto& result : inversion.segments)
        ASSERT_EQ(result.status, Status::OneKernel);
    check_secondary(schema, expanded, inversion);
}

TEST(EqmomInversionTest, AtomicAndOneKernelLimitsCertifyEveryStoredOrder)
{
    for (const unsigned n : {1u, 2u})
    {
        const auto schema = family({beta(0, 1, n, n + 1), beta(1, 3, n, n + 1), tail(3, n, n + 1)});
        EqmomExpandedMoments blocks;
        append(blocks, analytical_moments(Kernel::Beta, {}, 0., 2 * n + 1));
        append(blocks, analytical_moments(Kernel::Beta, {{2., 0.}}, 0., 2 * n + 1));
        append(blocks, analytical_moments(Kernel::ShiftedGamma, {{.5, .75}}, 0., 2 * n + 1));
        auto result = invert_eqmom_moments(schema, blocks);
        ASSERT_TRUE(result.valid());
        EXPECT_EQ(result.segments[0].status, Status::Empty);
        EXPECT_EQ(result.segments[0].active_components, 0u);
        EXPECT_EQ(result.segments[1].status, Status::EndpointDirac);
        ASSERT_EQ(result.segments[1].active_components, 1u);
        expect_relative(result.segments[1].components[0].physical_mean_kg, 1.);
        expect_relative(result.segments[1].components[0].weight, 2.);
        EXPECT_EQ(result.segments[2].status, Status::Dirac);
        check_secondary(schema, blocks, result);

        for (std::size_t r = 0; r < 3; ++r)
        {
            const auto kernel = schema.segments()[r].kernel;
            auto zero = analytical_moments(kernel, {{1., 0.}}, 0., 2 * n + 1);
            EXPECT_EQ(invert_eqmom_segment(schema, r, zero).status,
                r == 0 ? Status::SupportViolation : Status::EndpointDirac);
            if (kernel == Kernel::Beta)
            {
                EXPECT_EQ(invert_eqmom_segment(schema, r, analytical_moments(kernel, {{1., 1.}}, 0., 2 * n + 1)).status,
                    Status::SupportViolation);
                EXPECT_EQ(
                    invert_eqmom_segment(schema, r, analytical_moments(kernel, {{.25, 0.}, {.75, 1.}}, 0., 2 * n + 1))
                        .status,
                    Status::SupportViolation);
                const auto nearly_rank_one =
                    analytical_moments(kernel, {{0x1p-48, 0.}, {1. - 0x1p-48, 1.}}, 0., 2 * n + 1);
                EXPECT_EQ(invert_eqmom_segment(schema, r, nearly_rank_one).status, Status::SupportViolation);
                if (n == 2)
                {
                    constexpr double near = 1. - 0x1p-48, higher = near - 0x1p-49;
                    const std::array unresolved_upper{1., near, higher, higher, higher};
                    EXPECT_EQ(invert_eqmom_segment(schema, r, unresolved_upper).status, Status::SupportViolation);
                }
            }
            else
            {
                zero[2] = .125;
                EXPECT_FALSE(invert_eqmom_segment(schema, r, zero).valid());
            }
            if (n == 2)
            {
                const auto single = analytical_moments(kernel, {{3., .5}}, .125);
                EXPECT_EQ(invert_eqmom_segment(schema, r, single).status, Status::OneKernel);
                // The first three moments still identify the same broad kernel.
                // A zero third or fourth moment contradicts the positive lower-order moments.
                for (unsigned k : {3u, 4u})
                {
                    auto inconsistent = single;
                    inconsistent[k] = 0.;
                    EXPECT_FALSE(invert_eqmom_segment(schema, r, inconsistent).valid());
                }
                auto inconsistent_atom = analytical_moments(kernel, {{1., .5}}, 0.);
                inconsistent_atom[4] *= 1.5;
                EXPECT_FALSE(invert_eqmom_segment(schema, r, inconsistent_atom).valid());
            }
        }
    }
    const auto schema = family({beta(0, 2, 2, 3), beta(2, 5, 2, 5), tail(5, 2, 4)});
    EqmomExpandedMoments pair;
    append(pair, analytical_moments(Kernel::Beta, {{1., .25}, {3., .75}}, 0.));
    append(pair, analytical_moments(Kernel::Beta, {{2., 0.}, {1., .5}}, 0.));
    append(pair, analytical_moments(Kernel::ShiftedGamma, {{4., 0.}, {2., 1.5}}, 0.));
    const auto result = invert_eqmom_moments(schema, pair);
    for (const auto& segment : result.segments)
        ASSERT_EQ(segment.status, Status::AtomicPair);
    check_secondary(schema, pair, result);
}

TEST(EqmomInversionTest, DistinctAdmissibleBetaWidthsForTheSameFiveMomentsAreRejected)
{
    const auto schema = family({beta(0, 1, 2, 3)});
    // The first branch has dyadic moments. A second positive, interior solution of the
    // common-width closure yields the same five raw moments with a materially different width.
    const auto first = analytical_moments(Kernel::Beta, {{.5, .03125}, {.5, .25}}, 1.);
    const auto second = analytical_moments(Kernel::Beta,
        {{.813158238227385, .06209328329652042}, {1. - .813158238227385, .4824046524381369}}, .7267315539291065);
    expect_block(second, first);
    EXPECT_EQ(invert_eqmom_segment(schema, 0, first).status, Status::AmbiguousWidth);
    const auto centered =
        eqmom_test::with_coordinates(schema, std::array{EqmomCoordinateKind::PhysicalMass}, centered_versions);
    EXPECT_EQ(invert_eqmom_segment(centered, 0, first).status, Status::AmbiguousWidth);
}

using Rational = boost::multiprecision::cpp_rational;
using ExactBlock = std::array<Rational, 5>;

// Compute the rising-factorial moments and mixture in exact rational arithmetic.
// Conversion of the complete extensive order is the only binary64 rounding.
ExactBlock exact_kernel(Kernel kernel, double count, double mean, double width)
{
    ExactBlock moments{Rational(count)};
    for (std::size_t k = 1; k < moments.size(); ++k)
    {
        const Rational offset = Rational(k - 1) * Rational(width);
        moments[k] = moments[k - 1] * (Rational(mean) + offset);
        if (kernel == Kernel::Beta)
            moments[k] /= 1 + offset;
    }
    return moments;
}

struct ConditioningCase
{
    Kernel kernel;
    double low, high, low_fraction, width;
};

std::array<double, 5> rounded_mixture(ConditioningCase test, double count)
{
    const auto a = exact_kernel(test.kernel, test.low_fraction * count, test.low, test.width);
    const auto b = exact_kernel(test.kernel, (1 - test.low_fraction) * count, test.high, test.width);
    std::array<double, 5> moments;
    for (std::size_t k = 0; k < moments.size(); ++k)
        moments[k] = Rational(a[k] + b[k]).convert_to<double>();
    return moments;
}

EqmomPopulationSchema conditioning_schema(
    Kernel kernel, EqmomCoordinateKind coordinate, double alpha, unsigned nodes, EqmomClosureVersions versions)
{
    const double lower = alpha * alpha * alpha;
    const double root_upper = alpha + 1;
    auto spec = kernel == Kernel::Beta ? beta(lower, root_upper * root_upper * root_upper, nodes, nodes + 1)
                                       : tail(lower, nodes, nodes + 1);
    spec.coordinate = coordinate;
    return family({spec}, 1, alpha == 0 ? Lower::OpenZero : Lower::ClosedPhysicalMinimum, versions);
}

Rational oracle_mass(Kernel kernel, EqmomCoordinateKind coordinate, double alpha, const ExactBlock& raw)
{
    const Rational a(alpha), origin = a * a * a;
    if (coordinate == EqmomCoordinateKind::CubeRootPhysicalMass)
        return origin * raw[0] + 3 * a * a * raw[1] + 3 * a * raw[2] + raw[3];
    const Rational scale = kernel == Kernel::Beta ? 1 + 3 * a * (a + 1) : Rational(1);
    return origin * raw[0] + scale * raw[1];
}

double oracle_abscissa(Kernel kernel, EqmomCoordinateKind coordinate, double alpha, double x)
{
    return oracle_mass(kernel, coordinate, alpha, exact_kernel(kernel, 1., x, 0.)).convert_to<double>();
}

void expect_certificate(const EqmomSegmentInversion& result, std::size_t orders)
{
    ASSERT_TRUE(result.valid());
    EXPECT_LE(result.relative_mass_error, 512 * epsilon);
    for (std::size_t k = 0; k < orders; ++k)
        EXPECT_LE(result.relative_moment_errors[k], 512 * epsilon);
}

void expect_exact_forward(Kernel kernel, EqmomCoordinateKind coordinate, double alpha, std::span<const double> raw,
    const EqmomSegmentInversion& result)
{
    expect_certificate(result, raw.size());
    ExactBlock expected{}, reconstructed{};
    for (std::size_t k = 0; k < raw.size(); ++k)
        expected[k] = Rational(raw[k]);
    for (std::size_t i = 0; i < result.active_components; ++i)
    {
        const auto& component = result.components[i];
        const auto moments = exact_kernel(kernel, component.weight, component.local_mean, component.width);
        const double physical_mean =
            (oracle_mass(kernel, coordinate, alpha, moments) / moments[0]).convert_to<double>();
        expect_relative(component.physical_mean_kg, physical_mean, 512 * epsilon);
        for (std::size_t k = 0; k < raw.size(); ++k)
            reconstructed[k] += moments[k];
    }
    for (std::size_t k = 0; k < raw.size(); ++k)
        expect_relative(reconstructed[k].convert_to<double>(), raw[k], 512 * epsilon);
    const Rational expected_kg = oracle_mass(kernel, coordinate, alpha, expected);
    const Rational actual_kg = oracle_mass(kernel, coordinate, alpha, reconstructed);
    EXPECT_LE((boost::multiprecision::abs(actual_kg - expected_kg) / expected_kg).convert_to<double>(), 512 * epsilon);
}

TEST(EqmomCenteredInversionTest, ExactSmallMeansAcrossCoordinatesCountsAndOffsets)
{
    using enum EqmomCoordinateKind;
    std::array<int, 2> accepted{};
    for (const auto kernel : {Kernel::Beta, Kernel::ShiftedGamma})
        for (const auto coordinate : {PhysicalMass, CubeRootPhysicalMass})
            for (const double alpha : {0., 1., 0x1p10, 0x1p20})
            {
                const auto v2 = conditioning_schema(kernel, coordinate, alpha, 2, {});
                const auto v3 = conditioning_schema(kernel, coordinate, alpha, 2, centered_versions);
                for (const int exponent : {-4, -12, -24, -40})
                    for (const double count : {0x1p-700, 1., 0x1p700})
                    {
                        SCOPED_TRACE(::testing::Message() << "kernel " << static_cast<int>(kernel) << " coordinate "
                                                          << static_cast<int>(coordinate) << " alpha " << alpha
                                                          << " exponent " << exponent << " count " << count);
                        const double p = std::scalbn(1., exponent);
                        const ConditioningCase test{kernel, .5 * p, 1.25 * p, .25, .125 * p};
                        const auto raw = rounded_mixture(test, count);
                        const auto old = invert_eqmom_segment(v2, 0, raw);
                        const auto centered = invert_eqmom_segment(v3, 0, raw);
                        accepted[0] += old.valid();
                        accepted[1] += centered.valid();
                        const double lo = oracle_abscissa(kernel, coordinate, alpha, test.low);
                        const double hi = oracle_abscissa(kernel, coordinate, alpha, test.high);
                        if (!(lo > v3.segments()[0].lower_mass_kg && hi > lo))
                        {
                            EXPECT_FALSE(centered.valid());
                            continue;
                        }
                        ASSERT_EQ(centered.status, Status::TwoKernels);
                        expect_exact_forward(kernel, coordinate, alpha, raw, centered);
                        expect_relative(centered.components[0].local_mean, test.low, 2e-9);
                        expect_relative(centered.components[1].local_mean, test.high, 2e-9);
                        expect_relative(centered.components[0].weight, .25 * count, 2e-9);
                        expect_relative(centered.components[1].weight, .75 * count, 2e-9);
                        const auto components = std::span{centered.components}.first(centered.active_components);
                        for (const auto& component : components)
                            expect_relative(component.width, test.width, 2e-9);
                    }
            }
    RecordProperty("v2_accepted", accepted[0]);
    RecordProperty("v3_accepted", accepted[1]);
}

TEST(EqmomCenteredInversionTest, ThreeOrdersResolveSmallVarianceAndScaledEndpoints)
{
    for (const auto kernel : {Kernel::Beta, Kernel::ShiftedGamma})
    {
        const auto v2 = conditioning_schema(kernel, EqmomCoordinateKind::PhysicalMass, 0, 1, {});
        const auto v3 = conditioning_schema(kernel, EqmomCoordinateKind::PhysicalMass, 0, 1, centered_versions);
        for (const double count : {0x1p-700, 1., 0x1p700})
            for (const int exponent : {-4, -12, -24, -40})
            {
                const double delta = std::scalbn(1., exponent);
                const double mean = kernel == Kernel::Beta ? 1 - delta : delta;
                const auto exact = exact_kernel(kernel, count, mean, delta / 4);
                const std::array raw{
                    exact[0].convert_to<double>(), exact[1].convert_to<double>(), exact[2].convert_to<double>()};
                const auto legacy = invert_eqmom_segment(v2, 0, raw);
                const auto result = invert_eqmom_segment(v3, 0, raw);
                SCOPED_TRACE(exponent);
                if (kernel == Kernel::Beta && exponent == -40)
                {
                    // The second order rounds to the same value as the atom's.
                    EXPECT_EQ(result.status, Status::Dirac);
                    EXPECT_EQ(legacy.status, Status::Dirac);
                    continue;
                }
                ASSERT_EQ(result.status, Status::OneKernel);
                expect_certificate(result, raw.size());
                expect_relative(result.components[0].local_mean, mean);
                expect_relative(result.components[0].width, delta / 4, 1e-6);
                if (kernel == Kernel::Beta && exponent == -24)
                    EXPECT_EQ(legacy.status, Status::Dirac);
            }
    }
}

TEST(EqmomCenteredInversionTest, ReflectedBetaMixturesExposeFourthOrderInputLimit)
{
    using enum EqmomCoordinateKind;
    for (const auto coordinate : {PhysicalMass, CubeRootPhysicalMass})
        for (const double alpha : {0., 1., 0x1p10, 0x1p20})
        {
            const auto v2 = conditioning_schema(Kernel::Beta, coordinate, alpha, 2, {});
            const auto v3 = conditioning_schema(Kernel::Beta, coordinate, alpha, 2, centered_versions);
            for (const int exponent : {-4, -12, -24, -40})
                for (const double count : {0x1p-700, 1., 0x1p700})
                {
                    SCOPED_TRACE(::testing::Message() << "coordinate " << static_cast<int>(coordinate) << " alpha "
                                                      << alpha << " exponent " << exponent << " count " << count);
                    const double delta = std::scalbn(1., exponent);
                    const ConditioningCase test{Kernel::Beta, 1 - 1.25 * delta, 1 - .5 * delta, .75, delta / 8};
                    const auto raw = rounded_mixture(test, count);
                    const auto old = invert_eqmom_segment(v2, 0, raw);
                    const auto centered = invert_eqmom_segment(v3, 0, raw);
                    if (exponent == -4)
                    {
                        EXPECT_EQ(old.status, Status::TwoKernels);
                        ASSERT_EQ(centered.status, Status::TwoKernels);
                        expect_exact_forward(test.kernel, coordinate, alpha, raw, centered);
                        expect_relative(1 - centered.components[0].local_mean, 1 - test.low, 2e-8);
                        expect_relative(1 - centered.components[1].local_mean, 1 - test.high, 2e-8);
                        expect_relative(centered.components[0].weight, .75 * count, 2e-8);
                        expect_relative(centered.components[0].width, test.width, 2e-8);
                    }
                    else if (exponent == -40)
                    {
                        // At this separation the supplied orders are also those of a Dirac.
                        const double p = std::fma(.75, test.low, .25 * test.high);
                        const auto endpoint =
                            oracle_abscissa(test.kernel, coordinate, alpha, p) < v3.segments()[0].upper_mass_kg
                                ? Status::Dirac
                                : Status::SupportViolation;
                        EXPECT_EQ(old.status, endpoint);
                        EXPECT_EQ(centered.status, endpoint);
                    }
                    else
                    {
                        EXPECT_EQ(old.status, exponent == -12 ? Status::AtomicPair : Status::Dirac);
                        EXPECT_EQ(centered.status, Status::IllConditioned);
                    }
                }
        }
}

TEST(EqmomCenteredInversionTest, RareTailAndNearZeroWidthsPreserveIndependentNodes)
{
    using enum EqmomCoordinateKind;
    std::array<int, 2> accepted{};
    for (const auto kernel : {Kernel::Beta, Kernel::ShiftedGamma})
        for (const auto coordinate : {PhysicalMass, CubeRootPhysicalMass})
        {
            const auto v2 = conditioning_schema(kernel, coordinate, 0, 2, {});
            const auto v3 = conditioning_schema(kernel, coordinate, 0, 2, centered_versions);
            for (const auto test : {ConditioningCase{kernel, 0x1p-48, .5, 1 - 0x1p-24, 0},
                     ConditioningCase{kernel, .25, .625, .25, 0x1p-25},
                     ConditioningCase{kernel, .125 - 0x1p-9, .125 + 0x1p-9, .25, 0x1p-38},
                     ConditioningCase{kernel, .5 - 0x1p-8, .5 + 0x1p-8, .25, 0},
                     ConditioningCase{kernel, .5 - 0x1p-20, .5 + 0x1p-20, .25, 0}})
                for (const double count : {0x1p-700, 1., 0x1p700})
                {
                    SCOPED_TRACE(::testing::Message() << "kernel " << static_cast<int>(kernel) << " coordinate "
                                                      << static_cast<int>(coordinate) << " low " << test.low
                                                      << " width " << test.width << " count " << count);
                    const auto raw = rounded_mixture(test, count);
                    const auto old = invert_eqmom_segment(v2, 0, raw);
                    const auto centered = invert_eqmom_segment(v3, 0, raw);
                    accepted[0] += old.valid();
                    accepted[1] += centered.valid();
                    if (test.high - test.low < 0x1p-18)
                    {
                        EXPECT_EQ(centered.status, Status::IllConditioned);
                        continue;
                    }
                    ASSERT_EQ(centered.status, test.width > 0 ? Status::TwoKernels : Status::AtomicPair);
                    expect_exact_forward(kernel, coordinate, 0, raw, centered);
                    expect_relative(centered.components[0].local_mean, test.low, 2e-7);
                    expect_relative(centered.components[1].local_mean, test.high, 2e-7);
                    expect_relative(centered.components[0].weight, test.low_fraction * count, 2e-7);
                    expect_relative(centered.components[1].weight, (1 - test.low_fraction) * count, 2e-7);
                    if (test.width == 0x1p-38)
                        EXPECT_EQ(old.status, Status::IllConditioned);
                    expect_relative(centered.components[0].width, test.width, test.width == 0x1p-38 ? .02 : 2e-6);
                }
        }
    RecordProperty("v2_accepted", accepted[0]);
    RecordProperty("v3_accepted", accepted[1]);
}

TEST(EqmomCenteredInversionTest, ResolvesReflectedWidthsWithNonDyadicMeanQuotient)
{
    using enum EqmomCoordinateKind;
    constexpr ConditioningCase test{Kernel::Beta, 0x1.fbp-1, 0x1.fep-1, .125, 0x1.47ae147ae147bp-14};
    for (const auto coordinate : {PhysicalMass, CubeRootPhysicalMass})
    {
        const auto v2 = conditioning_schema(test.kernel, coordinate, 1, 2, {});
        const auto v3 = conditioning_schema(test.kernel, coordinate, 1, 2, centered_versions);
        for (const double count : {0x1p-700, 1., 3.25, 0x1p700})
        {
            SCOPED_TRACE(count);
            const auto raw = rounded_mixture(test, count);
            EXPECT_EQ(invert_eqmom_segment(v2, 0, raw).status, Status::IllConditioned);
            const auto centered = invert_eqmom_segment(v3, 0, raw);
            ASSERT_EQ(centered.status, Status::TwoKernels);
            expect_exact_forward(test.kernel, coordinate, 1, raw, centered);
            expect_relative(1 - centered.components[0].local_mean, 1 - test.low, 2e-5);
            expect_relative(1 - centered.components[1].local_mean, 1 - test.high, 2e-5);
            expect_relative(centered.components[0].weight, test.low_fraction * count, 2e-5);
            expect_relative(centered.components[0].width, test.width, 5e-4);
        }
    }
}

TEST(EqmomCenteredInversionTest, EnclosesTheAnnularCubicBetaRootNearTheVarianceLimit)
{
    constexpr double lower = 4.9433075613440102e-24, upper = 4.38038928024053e-14;
    auto spec = beta(lower, upper, 2, 4);
    spec.coordinate = EqmomCoordinateKind::CubeRootPhysicalMass;
    const auto schema = family({spec}, 2.14e-21, Lower::ClosedPhysicalMinimum, centered_versions);
    const std::array half_step{
        358505519.73255515, 1128410.0008139436, 3587.1183808334995, 11.515680838840748, 0.03732990744700846};
    const auto fit = invert_eqmom_segment(schema, 0, half_step);
    ASSERT_EQ(fit.status, Status::TwoKernels);
    const auto expanded = EqmomExpandedMoments{{half_step.begin(), half_step.end()}};
    const auto rule = build_eqmom_quadrature(schema, expanded, EqmomFamilyInversion{{fit}});
    EXPECT_EQ(rule.points.size(), 8u);
    expect_certificate(fit, half_step.size());

    const std::array pure_birth{
        986471731.09521627, 3104957.4748053807, 9870.3913667029847, 31.68678802896272, 0.10271773838324667};
    const auto single = invert_eqmom_segment(schema, 0, pure_birth);
    ASSERT_EQ(single.status, Status::OneKernel);
    expect_certificate(single, pure_birth.size());
    const auto birth_rule = build_eqmom_quadrature(schema, {{pure_birth.begin(), pure_birth.end()}}, {{single}});
    ASSERT_EQ(birth_rule.points.size(), 4u);
    for (const auto& point : birth_rule.points)
    {
        EXPECT_GT(point.weight, 0.);
        EXPECT_GT(point.physical_mass_kg, lower);
        EXPECT_LT(point.physical_mass_kg, upper);
    }
}

TEST(EqmomCenteredInversionTest, CertifiesTheCubicBetaBirthAfterNativeMassRecovery)
{
    constexpr double lower = 5.0744581415484576e-22 / std::numbers::e, upper = 4.4078864244546934e-14;
    auto spec = beta(lower, upper, 2, 4);
    spec.coordinate = EqmomCoordinateKind::CubeRootPhysicalMass;
    const auto schema = family({spec}, 2.1411969704311708e-21, Lower::ClosedPhysicalMinimum, centered_versions);
    const std::array birth{
        4279803.9653055929, 8977.1540282366732, 19.018039324298279, 0.040687639416053994, 8.789965910869497e-05};
    const auto single = invert_eqmom_segment(schema, 0, birth);
    ASSERT_EQ(single.status, Status::OneKernel);
    expect_certificate(single, birth.size());
    const auto rule = build_eqmom_quadrature(schema, {{birth.begin(), birth.end()}}, {{single}});
    ASSERT_EQ(rule.points.size(), 4u);
    for (const auto& point : rule.points)
    {
        EXPECT_GT(point.weight, 0.);
        EXPECT_GT(point.physical_mass_kg, lower);
        EXPECT_LT(point.physical_mass_kg, upper);
    }
}

TEST(EqmomCenteredInversionTest, RetainsSubnormalExtensiveOrdersThroughBinaryPrepass)
{
    using enum EqmomCoordinateKind;
    constexpr ConditioningCase test{Kernel::ShiftedGamma, .25, .5, .25, .03125};
    constexpr double count = 0x1p-1030;
    const auto raw = rounded_mixture(test, count);
    // All five exact dyadic orders fit on the subnormal lattice.
    ASSERT_TRUE(std::ranges::all_of(raw, [](double order) { return std::fpclassify(order) == FP_SUBNORMAL; }));
    for (const auto coordinate : {PhysicalMass, CubeRootPhysicalMass})
    {
        const auto schema = conditioning_schema(test.kernel, coordinate, 0, 2, centered_versions);
        const auto result = invert_eqmom_segment(schema, 0, raw);
        ASSERT_EQ(result.status, Status::TwoKernels);
        expect_exact_forward(test.kernel, coordinate, 0, raw, result);
        expect_relative(result.components[0].local_mean, test.low, 1e-9);
        expect_relative(result.components[1].local_mean, test.high, 1e-9);
        expect_relative(result.components[0].width, test.width, 1e-9);
    }
}

TEST(EqmomCenteredInversionTest, RawExponentCanExceedTheRangeOfADyadicDouble)
{
    constexpr double count = 3 * std::numeric_limits<double>::denorm_min();
    constexpr double mean = 0x1.8p1023;
    constexpr double mass_scale = 0x1p-1000;
    const auto exact = exact_kernel(Kernel::ShiftedGamma, count, mean, mean);
    const std::array raw{exact[0].convert_to<double>(), exact[1].convert_to<double>(), exact[2].convert_to<double>()};
    ASSERT_EQ(std::ilogb(raw[1]) - std::ilogb(raw[0]), 1024);
    for (const auto versions : {EqmomClosureVersions{}, centered_versions})
    {
        const auto schema = family({tail(0, 1, 2)}, mass_scale, Lower::OpenZero, versions);
        const auto result = invert_eqmom_segment(schema, 0, raw);
        ASSERT_EQ(result.status, Status::OneKernel);
        expect_certificate(result, raw.size());
        EXPECT_EQ(result.components[0].weight, count);
        expect_relative(result.components[0].local_mean, mean);
        expect_relative(result.components[0].width, mean);
        expect_relative(result.components[0].physical_mean_kg, 0x1.8p23);
    }
}

TEST(EqmomCenteredInversionTest, EndpointAndSingularRangeCertificates)
{
    using enum EqmomCoordinateKind;
    for (const auto kernel : {Kernel::Beta, Kernel::ShiftedGamma})
        for (const auto coordinate : {PhysicalMass, CubeRootPhysicalMass})
        {
            const auto open = conditioning_schema(kernel, coordinate, 0, 2, centered_versions);
            const auto owned = conditioning_schema(kernel, coordinate, 1, 2, centered_versions);
            const std::array empty{0., 0., 0., 0., 0.}, lower{1., 0., 0., 0., 0.};
            EXPECT_EQ(invert_eqmom_segment(open, 0, empty).status, Status::Empty);
            EXPECT_EQ(invert_eqmom_segment(open, 0, lower).status, Status::SupportViolation);
            EXPECT_EQ(invert_eqmom_segment(owned, 0, lower).status, Status::EndpointDirac);
            const auto pair = rounded_mixture({kernel, 0, .5, .75, 0}, 1.);
            EXPECT_EQ(invert_eqmom_segment(open, 0, pair).status, Status::SupportViolation);
            const auto atomic = invert_eqmom_segment(owned, 0, pair);
            ASSERT_EQ(atomic.status, Status::AtomicPair);
            EXPECT_EQ(atomic.components[0].local_mean, 0.);
            EXPECT_EQ(atomic.components[0].physical_mean_kg, 1.);
            expect_certificate(atomic, pair.size());

            const auto single = rounded_mixture({kernel, .5, .5, .25, .125}, 1.);
            const auto one = invert_eqmom_segment(owned, 0, single);
            ASSERT_EQ(one.status, Status::OneKernel);
            expect_certificate(one, single.size());
            const EqmomExpandedMoments expanded{{single.begin(), single.end()}};
            EXPECT_NO_THROW((void) build_eqmom_quadrature(owned, expanded, {{one}}));
            auto corrupted = single;
            corrupted[4] = 0.;
            EXPECT_EQ(invert_eqmom_segment(open, 0, corrupted).status, Status::InconsistentRank);
            corrupted[4] = -1.;
            EXPECT_EQ(invert_eqmom_segment(open, 0, corrupted).status, Status::InvalidInput);

            if (kernel == Kernel::Beta)
            {
                const auto upper = rounded_mixture({kernel, .5, 1, .25, 0}, 1.);
                EXPECT_EQ(invert_eqmom_segment(owned, 0, upper).status, Status::SupportViolation);
            }
            else
            {
                const std::array range_defect{1., 1., 2., 4., 9.};
                EXPECT_EQ(invert_eqmom_segment(open, 0, range_defect).status, Status::InconsistentRank);
            }
        }
}

struct PerturbedAtom
{
    Kernel kernel;
    double lower_root, local_mean;
    std::array<double, 5> witness;
};

constexpr std::array perturbed_atoms{PerturbedAtom{Kernel::ShiftedGamma, 3., 13.,
                                         {0.00390625, 0.05078125, 0.66015625, 8.5820312500000053, 111.56640625}},
    PerturbedAtom{Kernel::Beta, 1., .5, {0x1p-8, 0x1p-9, 0x1p-10, 0x1p-11 * (1 + 8 * epsilon), 0x1p-12}}};

TEST(EqmomCenteredInversionTest, DegenerateGammaAndBetaAdmitCertifiedPerturbedAtoms)
{
    for (const auto& fixture : perturbed_atoms)
    {
        SCOPED_TRACE(static_cast<int>(fixture.kernel));
        const auto schema = conditioning_schema(
            fixture.kernel, EqmomCoordinateKind::CubeRootPhysicalMass, fixture.lower_root, 2, centered_versions);
        const auto& raw = fixture.witness;
        // The centered variance is exactly zero. A higher-order residual
        // therefore makes the rank-two Hankel determinant negative.
        EXPECT_EQ(Rational(raw[0]) * Rational(raw[2]), Rational(raw[1]) * Rational(raw[1]));
        EXPECT_NE(Rational(raw[0]) * Rational(raw[3]), Rational(raw[1]) * Rational(raw[2]));
        const auto result = invert_eqmom_segment(schema, 0, raw);
        ASSERT_EQ(result.status, Status::Dirac);
        ASSERT_EQ(result.active_components, 1u);
        const auto& component = result.components.front();
        EXPECT_EQ(component.weight, raw[0]);
        EXPECT_EQ(component.local_mean, fixture.local_mean);
        EXPECT_EQ(component.width, 0.);
        const auto expected = exact_kernel(fixture.kernel, component.weight, component.local_mean, 0.);
        for (std::size_t k = 0; k < raw.size(); ++k)
        {
            const Rational stated(raw[k]);
            const Rational error = boost::multiprecision::abs(stated - expected[k]) / std::max(stated, expected[k]);
            EXPECT_LE(error.convert_to<double>(), 128 * epsilon);
            EXPECT_LE(result.relative_moment_errors[k], 128 * epsilon);
        }
        const EqmomExpandedMoments expanded{{raw.begin(), raw.end()}};
        const auto rule = build_eqmom_quadrature(schema, expanded, {{result}});
        ASSERT_EQ(rule.points.size(), 1u);
        EXPECT_TRUE(rule.points.front().is_dirac);
    }
}

TEST(EqmomCenteredInversionTest, DegenerateAtomsRejectRawErrorsAbove128Epsilon)
{
    for (const auto& fixture : perturbed_atoms)
    {
        const auto schema = conditioning_schema(
            fixture.kernel, EqmomCoordinateKind::CubeRootPhysicalMass, fixture.lower_root, 2, centered_versions);
        const auto exact = exact_kernel(fixture.kernel, fixture.witness[0], fixture.local_mean, 0.);
        std::array<double, 5> raw{};
        std::ranges::transform(exact, raw.begin(), [](const Rational& x) { return x.convert_to<double>(); });
        for (const std::size_t order : {3, 4})
        {
            SCOPED_TRACE(static_cast<int>(fixture.kernel));
            SCOPED_TRACE(order);
            auto corrupted = raw;
            corrupted[order] *= 1 + 192 * epsilon;
            const double relative_error = (corrupted[order] - raw[order]) / corrupted[order];
            ASSERT_GT(relative_error, 128 * epsilon);
            ASSERT_LT(relative_error, 512 * epsilon);
            EXPECT_EQ(invert_eqmom_segment(schema, 0, corrupted).status, Status::IllConditioned);
        }
    }
}

TEST(EqmomCenteredInversionTest, TransportedGammaAtomsCertifyBeforeAndAfterCompactRecovery)
{
    constexpr auto coordinate = EqmomCoordinateKind::CubeRootPhysicalMass;
    const auto gamma = conditioning_schema(Kernel::ShiftedGamma, coordinate, .75, 2, centered_versions);
    const auto beta_schema = conditioning_schema(Kernel::Beta, coordinate, 0., 2, centered_versions);
    // Kinetic ALE perturbed the raw orders. Compact recovery then moved M3 by six ULPs.
    const std::array packed{0x1.f33334e901ddap+12, 0x1.766667aec1662p+12, 0x1.18cccdc3110cap+12, 0x1.a53334a499928p+11,
        0x1.3be6677b732e1p+11};
    auto prepack = packed;
    prepack[3] = 0x1.a53334a49992ep+11;
    ASSERT_GT(Rational(packed[0]) * Rational(packed[2]), Rational(packed[1]) * Rational(packed[1]));
    for (const auto& raw : {packed, prepack})
    {
        SCOPED_TRACE(raw[3] == packed[3] ? "post-pack" : "pre-pack");
        const auto fit = invert_eqmom_segment(gamma, 0, raw);
        ASSERT_EQ(fit.status, Status::Dirac);
        ASSERT_EQ(fit.active_components, 1u);
        EXPECT_EQ(fit.components[0].weight, raw[0]);
        expect_relative(fit.components[0].local_mean, raw[1] / raw[0]);
        EXPECT_EQ(fit.components[0].width, 0.);
        expect_certificate(fit, raw.size());
        for (const double error : fit.relative_moment_errors)
            EXPECT_LE(error, 128 * epsilon);
        const auto rule = build_eqmom_quadrature(gamma, {{raw.begin(), raw.end()}}, {{fit}});
        ASSERT_EQ(rule.points.size(), 1u);
        EXPECT_TRUE(rule.points[0].is_dirac);
        EXPECT_EQ(rule.points[0].weight, raw[0]);
    }
    EXPECT_EQ(invert_eqmom_segment(beta_schema, 0, packed).status, Status::SupportViolation);
}

TEST(EqmomCenteredInversionTest, NearAtomPositiveVariancePreservesAResolvedKernel)
{
    constexpr double mean = .5, width = 0x1.8p-52;
    const auto schema =
        conditioning_schema(Kernel::ShiftedGamma, EqmomCoordinateKind::PhysicalMass, 0., 1, centered_versions);
    const auto exact = exact_kernel(Kernel::ShiftedGamma, 1., mean, width);
    const std::array raw{1., mean, exact[2].convert_to<double>()};
    // The three-order block has resolved variance inside the fallback's rounding allowance.
    EXPECT_EQ(raw[2] - mean * mean, 3 * 0x1p-54);
    const auto fit = invert_eqmom_segment(schema, 0, raw);
    ASSERT_EQ(fit.status, Status::OneKernel);
    expect_certificate(fit, raw.size());
    expect_relative(fit.components[0].width, width);
}

TEST(EqmomCenteredInversionTest, NearAtomRejectsExcessRawErrorAndResolvedNegativeVariance)
{
    const auto schema =
        conditioning_schema(Kernel::ShiftedGamma, EqmomCoordinateKind::PhysicalMass, 0., 2, centered_versions);
    constexpr double mean = .5, second = mean * mean, third = mean * second, fourth = mean * third;
    constexpr double variance = 3 * 0x1p-54;
    const std::array positive{1., mean, second + variance, third * (1 + 192 * epsilon), fourth};
    const auto status = invert_eqmom_segment(schema, 0, positive).status;
    EXPECT_TRUE(status == Status::InconsistentRank || status == Status::IllConditioned) << static_cast<int>(status);

    const std::array negative{1., mean, second - variance, third, fourth};
    EXPECT_EQ(invert_eqmom_segment(schema, 0, negative).status, Status::InconsistentRank);
}

using ReductionReason = EqmomBetaReductionReason;
constexpr auto reduction_band = EqmomBetaReductionPolicy::qualification();

ConditioningCase reduction_mixture(double p = .6, double fraction = 0x1p-10, double separation = 0x1p-6)
{
    // A rare low-mean component gives a resolved two-kernel predecessor
    // with small between-primary variance.
    return {Kernel::Beta, p - (1 - fraction) * separation, p + fraction * separation, fraction, .001};
}

EqmomExpandedMoments expanded_block(const std::array<double, 5>& block)
{
    return {{block.begin(), block.end()}};
}

ExactBlock exact_block(std::span<const double> block)
{
    ExactBlock exact{};
    std::ranges::transform(block, exact.begin(), [](double m) { return Rational(m); });
    return exact;
}

std::array<double, 5> rounded_block(const ExactBlock& block)
{
    std::array<double, 5> raw{};
    std::ranges::transform(block, raw.begin(), [](const Rational& order) { return order.convert_to<double>(); });
    return raw;
}

EqmomPopulationSchema cubic_beta_schema()
{
    auto segment = beta(0., 1., 2, 4);
    segment.coordinate = EqmomCoordinateKind::CubeRootPhysicalMass;
    return family({segment}, 1., Lower::OpenZero, centered_versions);
}

void check_beta_blend(
    const EqmomPopulationSchema& schema, ConditioningCase mixture, double chi, std::ostringstream& measurements)
{
    // On [0,1] kg the native stock is exactly M3, independent of either closure.
    const auto raw = rounded_mixture(mixture, 1.);
    const auto expanded = expanded_block(raw);
    const auto stock = moles(raw[3]);
    const auto compact = eqmom_pack_moments(schema, 1., stock, expanded);
    const auto recovered = eqmom_unpack_moments(schema, 1., stock, compact);
    EXPECT_EQ(recovered, expanded);
    EXPECT_EQ(eqmom_pack_moments(schema, 1., stock, recovered), compact);
    const auto inversion = invert_eqmom_moments(schema, recovered);
    const auto& fit = inversion.segments.front();
    ASSERT_EQ(fit.status, chi == 0 ? Status::TwoKernels : chi == 1 ? Status::ThreeKernels : Status::BlendedKernels);
    ASSERT_EQ(fit.active_components, chi == 0 ? 2u : chi == 1 ? 3u : 5u);
    expect_certificate(fit, 5);
    const auto components = std::span{fit.components}.first(fit.active_components);
    ExactBlock primary{}, secondary{};
    Rational primary_kg{}, secondary_kg{};
    const auto check_group = [&](std::span<const EqmomPrimaryComponent> group, double fraction)
    {
        ExactBlock moments{};
        for (std::size_t i = 0; i < group.size(); ++i)
        {
            const auto& component = group[i];
            EXPECT_GT(component.weight, 0.);
            EXPECT_GT(component.width, 0.);
            EXPECT_EQ(component.width, group.front().width);
            if (i)
                EXPECT_GT(component.local_mean, group[i - 1].local_mean);
            const auto orders = exact_kernel(Kernel::Beta, component.weight, component.local_mean, component.width);
            for (std::size_t k = 0; k < raw.size(); ++k)
                moments[k] += orders[k];
            primary_kg += Rational(component.weight) * Rational(component.physical_mean_kg);
        }
        // Each group must recover the *same* input after removing its mixing weight.
        expect_relative(moments[0].convert_to<double>(), fraction, 1e-8);
        for (std::size_t k = 0; k < raw.size(); ++k)
        {
            primary[k] += moments[k];
            expect_relative((moments[k] / moments[0]).convert_to<double>(), raw[k], 1e-14);
        }
    };
    if (chi < 1)
    {
        check_group(components.first(2), 1 - chi);
        expect_relative(components[0].local_mean, mixture.low, 1e-8);
        expect_relative(components[1].local_mean, mixture.high, 1e-8);
        expect_relative(components[0].width, mixture.width, 1e-8);
        expect_relative(components[1].weight, (1 - chi) * (1 - mixture.low_fraction), 1e-8);
    }
    if (chi > 0)
        check_group(components.last(3), chi);

    const auto rule = build_eqmom_quadrature(schema, recovered, inversion);
    ASSERT_EQ(rule.points.size(), 4 * fit.active_components);
    for (std::size_t i = 0; i < rule.points.size(); ++i)
    {
        const auto& point = rule.points[i];
        EXPECT_EQ(point.primary_component_index, i / 4);
        EXPECT_GT(point.weight, 0.);
        EXPECT_GT(point.local_coordinate, 0.);
        EXPECT_LT(point.local_coordinate, 1.);
        const auto orders = exact_kernel(Kernel::Beta, point.weight, point.local_coordinate, 0.);
        for (std::size_t k = 0; k < raw.size(); ++k)
            secondary[k] += orders[k];
        secondary_kg += Rational(point.weight) * Rational(point.physical_mass_kg);
    }
    expect_block(rounded_block(primary), raw, 1e-14);
    expect_block(rounded_block(secondary), raw, 1e-14);
    expect_relative(primary_kg.convert_to<double>(), raw[3], 1e-14);
    expect_relative(secondary_kg.convert_to<double>(), raw[3], 1e-14);
    Sum three_count;
    if (chi > 0)
        for (const auto& component : components.last(3))
            three_count += component.weight;
    measurements << three_count.value() << ' ' << std::ranges::max(fit.relative_moment_errors) << ' '
                 << fit.relative_mass_error << ' ' << rule.points.size() << '\n';
}

TEST(EqmomCenteredInversionTest, PositiveHomogeneousWidthAtTinyCompactLimits)
{
    using eqmom_inversion_detail::softmin_8;
    for (double compact : {.5, .01, 1e-4, 1e-6, 1e-8, 1e-200})
        for (double proportion : {.01, .5, .85, 1.})
        {
            const double target = compact * proportion, cap = compact * .85;
            const double u = softmin_8(target, cap), m = std::min(target, cap);
            EXPECT_EQ(u, softmin_8(cap, target));
            EXPECT_GT(u, .001 * compact);
            EXPECT_GE(u, .917 * m);
            EXPECT_LE(u, m); // The strict mathematical upper bound can round to m.
            const double expected = std::pow(std::pow(proportion, -8) + std::pow(.85, -8), -.125);
            expect_relative(u / compact, expected, 8 * epsilon);
        }
    constexpr double h = 1e-5;
    const double slope = (softmin_8(1 + h, 1) - softmin_8(1 - h, 1)) / (2 * h);
    expect_relative(slope, .5 * std::exp2(-.125), 1e-9);

    // Real inversions with eta=1. The shape constraint limits the compact
    // interval to O(sigma/sigma_max), well below 1e-6 at the narrow end.
    const auto schema = cubic_beta_schema();
    for (double sigma : {0x1p-8, 0x1p-12, 0x1p-16, 0x1p-20, 0x1p-24})
    {
        const auto raw = rounded_mixture({Kernel::Beta, sigma, .75, .75, sigma}, 1.);
        const auto fit = invert_eqmom_segment(schema, 0, raw);
        ASSERT_EQ(fit.status, Status::ThreeKernels);
        expect_certificate(fit, 5);
        EXPECT_GT(fit.components[0].width, .5 * sigma);
        EXPECT_LT(fit.components[0].width, .85 * sigma);
    }
}

TEST(EqmomCenteredInversionTest, InitiallyPinnedShouldersRespectTheReflectedInitialCut)
{
    const auto schema = cubic_beta_schema();
    // Strict interior dyadic atoms. At zero width the lower diagonal
    // bound exceeds the mean by .43798 and the moving left pin would
    // immediately move outward. The reflected block pins the upper cut.
    ExactBlock left{}, right{};
    for (auto [weight, x] : {std::pair{184., 3.}, {25., 84.}, {47., 157.}})
    {
        const auto a = exact_kernel(Kernel::Beta, weight / 256, x / 256, 0.);
        const auto b = exact_kernel(Kernel::Beta, weight / 256, 1 - x / 256, 0.);
        for (std::size_t k = 0; k < left.size(); ++k)
        {
            left[k] += a[k];
            right[k] += b[k];
        }
    }
    const auto a = invert_eqmom_segment(schema, 0, rounded_block(left));
    const auto b = invert_eqmom_segment(schema, 0, rounded_block(right));
    ASSERT_EQ(a.status, Status::ThreeKernels);
    ASSERT_EQ(b.status, a.status);
    expect_certificate(a, 5);
    expect_certificate(b, 5);
    // Evaluate the zero-width two-node orthogonal polynomial in raw coordinates.
    const Rational sum = (left[3] - left[1] * left[2]) / (left[2] - left[1] * left[1]);
    const double product = (sum * left[1] - left[2]).convert_to<double>();
    const double half = sum.convert_to<double>() / 2;
    const double margin = .75 * product / (half + std::sqrt(half * half - product));
    expect_relative(a.components[0].local_mean, margin, 32 * epsilon);
    EXPECT_GT(a.components[1].local_mean, left[1].convert_to<double>());
    for (std::size_t i = 0; i < 3; ++i)
    {
        const auto& x = a.components[i];
        const auto& y = b.components[2 - i];
        EXPECT_GT(x.width, 0.);
        EXPECT_EQ(y.width, x.width);
        EXPECT_EQ(y.weight, x.weight);
        EXPECT_EQ(y.local_mean, 1 - x.local_mean);
    }
}

TEST(EqmomCenteredInversionTest, Run20Step10Cell24352RetainsUnresolvedRankRejection)
{
    const auto schema = eqmom_test::annular_source_schema();
    constexpr std::array raw{
        13504929204.853741, 74658744.644652441, 412733.05794613238, 2281.8128529375967, 12.686387339626835};
    const auto [n, p, q, r, s] = exact_block(raw);
    const Rational determinant = n * (q * s - r * r) - p * (p * s - q * r) + q * (p * r - q * q);
    EXPECT_LT(determinant, 0);
    const auto fit = invert_eqmom_segment(schema, 0, raw);
    EXPECT_EQ(fit.status, Status::IllConditioned);
    EXPECT_EQ(fit.active_components, 0u);
}

TEST(EqmomCenteredInversionTest, BlendRetainsOnlySafeTwoKernelDonors)
{
    const auto schema = cubic_beta_schema();
    const auto sample = [&](ConditioningCase mixture)
    {
        SCOPED_TRACE(::testing::Message() << mixture.low << " " << mixture.high << " " << mixture.low_fraction);
        const auto raw = rounded_mixture(mixture, 1.);
        const auto fit = invert_eqmom_segment(schema, 0, raw);
        expect_certificate(fit, 5);
        if (!fit.valid())
            return -1.;
        if (fit.status == Status::TwoKernels)
            return 0.;
        if (fit.status == Status::ThreeKernels)
            return 1.;
        EXPECT_EQ(fit.status, Status::BlendedKernels);
        const auto& a = fit.components[0];
        const auto& b = fit.components[1];
        const double spread = std::sqrt(raw[2] - raw[1] * raw[1]);
        EXPECT_LT(std::max(raw[1] - a.local_mean, b.local_mean - raw[1]), 12 * spread);
        EXPECT_GT(std::min(a.weight, b.weight), 1e-4 * (a.weight + b.weight));
        EXPECT_GT(std::min(a.local_mean, 1 - b.local_mean), 1.5 * a.width);
        if (std::min(a.local_mean, 1 - b.local_mean) >= 2 * a.width)
            EXPECT_LT(fit.components[4].local_mean - fit.components[2].local_mean, b.local_mean - a.local_mean);
        return 1 - (a.weight + b.weight);
    };
    // Solve for sigma from Var(X)=(Var(primary)+sigma*mu*(1-mu))/(1+sigma).
    const auto distance = [&](double z, double x = .25, double y = .5, double f = .0011)
    {
        const double mu = x + f * (y - x);
        const double variance = (y - mu) * (y - mu) / (z * z);
        const double sigma = (variance - f * (1 - f) * (y - x) * (y - x)) / (mu * (1 - mu) - variance);
        return sample({Kernel::Beta, x, y, 1 - f, sigma});
    };
    for (int i = 0; i <= 64; ++i)
    {
        const double z = 4 + i * .25;
        SCOPED_TRACE(z);
        const double chi = distance(z);
        if (z > 6 && z < 12)
        {
            const double t = (z - 6) / 6;
            expect_relative(chi, t * t * (3 - 2 * t), 1e-8);
        }
        else
            EXPECT_TRUE(chi == 0 || chi == 1);
    }
    // One-sided slopes vanish at both joins. Away from the safe zone
    // the span veto may select pure Two, never a partial mixture.
    constexpr double h = 1e-4;
    EXPECT_EQ(distance(6 - h), 0.);
    EXPECT_LT(distance(6 + h), h * h);
    EXPECT_LT(1 - distance(12 - h), h * h);
    EXPECT_EQ(distance(12 + h), 1.);
    for (int i = 0; i <= 28; ++i)
    {
        const double f = std::pow(10., -8 + .25 * i);
        const double chi = sample({Kernel::Beta, .00242668, .0075, 1 - f, .00041275});
        if (f < 1e-4)
            EXPECT_EQ(chi, 1.);
        if (f > 1e-3)
            EXPECT_EQ(chi, 0.);
    }
    for (int i = 0; i <= 39; ++i)
    {
        const double eta = 1.05 + .05 * i;
        const double chi = sample({Kernel::Beta, eta / 32, .75, .75, 1. / 32});
        if (eta <= 1.5)
            EXPECT_EQ(chi, 1.);
        if (eta >= 2)
            EXPECT_EQ(chi, 0.);
    }
    for (double f : {.03, .05, .1, .25, .5})
        EXPECT_EQ(sample({Kernel::Beta, .125, .75, 1 - f, .01}), 0.);

    // Inside the ramp the spans cross near Z=10.519. Approach the
    // equality from the narrower side. Halving the distance should
    // quarter the residual three-node weight, with zero on the other side.
    const auto crossing = [&](double z) { return distance(z, .125, .375, .0015); };
    double lo = 10., hi = 11.;
    ASSERT_GT(crossing(lo), 0.);
    ASSERT_EQ(crossing(hi), 0.);
    for (int step = 0; step < 30; ++step)
    {
        const double mid = .5 * (lo + hi);
        (crossing(mid) > 0 ? lo : hi) = mid;
    }
    const double outer = crossing(hi - 2 * h), inner = crossing(hi - h);
    EXPECT_GT(inner, 0.);
    expect_relative(inner / outer, .25, .005);
    EXPECT_EQ(crossing(hi + h), 0.);

    // Independent centered Jacobi spans .101103 and .097831 straddle
    // the two-node span .1. Both Z values exceed 50, so a partial
    // transition at this crossing would reintroduce a distant donor.
    EXPECT_EQ(sample({Kernel::Beta, .4, .5, 1 - 5e-5, 1.25e-5}), 0.);
    EXPECT_EQ(sample({Kernel::Beta, .4, .5, 1 - 5e-5, 1.4e-5}), 1.);
    EXPECT_EQ(sample({Kernel::Beta, .0175, .05, 1 - 5e-5, .01}), 1.);
}

TEST(EqmomCenteredInversionTest, FractionAndEndpointShapeRampsPreserveBothBetaClosures)
{
    const auto schema = cubic_beta_schema();
    ASSERT_EQ(schema.max_quadrature_points(), 20u);
    std::ostringstream measurements;
    measurements << std::setprecision(17) << "trigger chi max_raw_error kg_error points\n";
    // Inverse cubic smoothstep at 1/4, 1/2 and 3/4. The end samples
    // straddle the two plateaus, away from roundoff at the breakpoints.
    for (const auto [t, chi] : {std::pair{-.3010299956639812, 0.}, std::pair{.32635182233306964, .25},
             std::pair{.5, .5}, std::pair{.6736481776669303, .75}, std::pair{1.3010299956639813, 1.}})
    {
        SCOPED_TRACE(chi);
        // Isolate the fraction signal with both primaries inside six spreads.
        const ConditioningCase near{Kernel::Beta, .125, .3, 1 - std::pow(10., -3 - t), .01};
        const auto raw = rounded_mixture(near, 1.);
        ASSERT_LT(near.high - raw[1], 6 * std::sqrt(raw[2] - raw[1] * raw[1]));
        measurements << "fraction ";
        check_beta_blend(schema, near, chi, measurements);
        const double eta = 2 - .5 * t;
        measurements << "shape ";
        check_beta_blend(schema, {Kernel::Beta, eta / 32, .75, .75, 1. / 32}, chi, measurements);
    }
    // Activate all three signals. Compute Z independently from the raw orders.
    const ConditioningCase both{Kernel::Beta, .0175, .15, 1 - std::pow(10., -3.5), .01};
    const auto raw = rounded_mixture(both, 1.);
    const double z = (both.high - raw[1]) / std::sqrt(raw[2] - raw[1] * raw[1]);
    const double t = (z - 6) / 6;
    ASSERT_GT(t, 0.);
    ASSERT_LT(t, 1.);
    measurements << "combined ";
    check_beta_blend(schema, both, 1 - .25 * (1 - t * t * (3 - 2 * t)), measurements);
    measurements << "bulk ";
    check_beta_blend(schema, {Kernel::Beta, .0021, .10, .95, .0009}, 0., measurements);
    // An extremely rare component now saturates independently of Z.
    measurements << "rare ";
    check_beta_blend(schema, {Kernel::Beta, .125, .375, 1 - 0x1p-21, .01}, 1., measurements);
    RecordProperty("blend_sweep", measurements.str());
}

TEST(EqmomCenteredInversionTest, ReflectionReversesEachBetaGroupIndependently)
{
    const auto schema = cubic_beta_schema();
    // Cancel the rising-factorial denominators so the two independently
    // generated extensive inputs are exact dyadic reflections.
    constexpr double count = 33 * 34 * 35;
    for (const double eta : {1., 1.75})
    {
        SCOPED_TRACE(eta);
        const auto left = rounded_mixture({Kernel::Beta, eta / 32, .75, .75, 1. / 32}, count);
        const auto right = rounded_mixture({Kernel::Beta, .25, 1 - eta / 32, .25, 1. / 32}, count);
        const auto a = invert_eqmom_segment(schema, 0, left);
        const auto b = invert_eqmom_segment(schema, 0, right);
        ASSERT_EQ(a.status, eta == 1 ? Status::ThreeKernels : Status::BlendedKernels);
        ASSERT_EQ(b.status, a.status);
        ASSERT_EQ(a.active_components, eta == 1 ? 3u : 5u);
        ASSERT_EQ(b.active_components, a.active_components);
        for (std::size_t i = 0; i < a.active_components; ++i)
        {
            const std::size_t j = a.active_components == 3 ? 2 - i : i < 2 ? 1 - i : 6 - i;
            const auto& x = a.components[i];
            const auto& y = b.components[j];
            EXPECT_EQ(y.width, x.width);
            EXPECT_EQ(y.weight, x.weight);
            EXPECT_EQ(y.local_mean, 1 - x.local_mean);
        }
    }
}

TEST(EqmomCenteredInversionTest, SaturatedEdgeSpansTheSupportCut)
{
    const auto schema = cubic_beta_schema();
    // Continue the rising-factorial polynomial through the upper cut.
    // The algebraic two-node root on the far side has no physical Beta
    // interpretation. All three raw blocks admit an interior certificate.
    const auto invert = [&](double offset)
    {
        const auto raw = rounded_mixture({Kernel::Beta, .25, 1 + offset, .25, 1. / 32}, 1.);
        return invert_eqmom_segment(schema, 0, raw);
    };
    const auto at_cut = invert(0.);
    ASSERT_EQ(at_cut.status, Status::ThreeKernels);
    for (double side : {-0x1p-34, 0x1p-34})
    {
        const auto fit = invert(side);
        ASSERT_EQ(fit.status, Status::ThreeKernels);
        expect_certificate(fit, 5);
        for (std::size_t k = 0; k < 3; ++k)
        {
            EXPECT_GT(fit.components[k].local_mean, 0.);
            EXPECT_LT(fit.components[k].local_mean, 1.);
            expect_relative(fit.components[k].local_mean, at_cut.components[k].local_mean, 2e-6);
            expect_relative(fit.components[k].weight, at_cut.components[k].weight, 2e-6);
        }
    }
}

TEST(EqmomCenteredInversionTest, MidpointAndUnderflowKeepPositiveWidths)
{
    const auto schema = cubic_beta_schema();
    for (double width : {.0004, .0009})
    {
        // The narrower mixture has an unrepresentable single-kernel
        // reference CDF. Cross the midpoint with a fixed skew direction.
        const auto fit = [&](double offset)
        {
            const double x = .5 - .4 * 0x1p-21 + offset;
            const auto raw = rounded_mixture({Kernel::Beta, x, x + .4, 1 - 0x1p-21, width}, 1.);
            return invert_eqmom_segment(schema, 0, raw);
        };
        const auto center = fit(0.);
        ASSERT_EQ(center.status, Status::ThreeKernels);
        const auto& primary = center.components[0];
        ASSERT_GT(primary.width, 0.);
        for (double side : {-1e-7, 1e-7})
        {
            const auto trial = fit(side);
            ASSERT_EQ(trial.status, Status::ThreeKernels);
            expect_certificate(trial, 5);
            expect_relative(trial.components[0].width, primary.width, 1e-7);
            for (std::size_t k = 0; k < 3; ++k)
                expect_relative(trial.components[k].weight, center.components[k].weight, 1e-6);
        }
    }
}

TEST(EqmomCenteredInversionTest, RecoversCubicBetaWithoutAnOuterPhantom)
{
    constexpr double lower = 1.8667888253607224e-22, upper = 4.4078864244546934e-14;
    auto segment = beta(lower, upper, 2, 4);
    segment.coordinate = EqmomCoordinateKind::CubeRootPhysicalMass;
    const auto schema = family({segment}, 2.1411969704311708e-21, Lower::ClosedPhysicalMinimum, centered_versions);
    const long double b = std::cbrt(static_cast<long double>(lower));
    const long double a = std::cbrt(static_cast<long double>(upper)) - b;
    const std::array<Rational, 4> kg_coefficients{
        Rational(lower), Rational(3 * b * b * a), Rational(3 * b * a * a), Rational(a * a * a)};
    const auto kg = [&](const ExactBlock& block)
    {
        Rational result = 0;
        for (std::size_t k = 0; k < kg_coefficients.size(); ++k)
            result += kg_coefficients[k] * block[k];
        return result;
    };

    // The first endpoint had no admissible common width. The second had a far
    // primary with weight 0.0044 and mean 0.691, despite M0 near 5.6e9.
    constexpr std::array blocks{
        std::array{5584887298.8971109, 11552542.618324278, 24719.065804378894, 54.651170875624373, 0.12570934819896568},
        std::array{
            5576335696.6164341, 11535720.048694275, 24682.427499500573, 54.564468182215606, 0.12549079379388767}};
    EXPECT_EQ(schema.moment_width(0), 5u);
    EXPECT_EQ(schema.max_quadrature_points(), 20u);
    for (const auto& raw : blocks)
    {
        SCOPED_TRACE(raw[0]);
        const auto reconstructed = invert_eqmom_segment(schema, 0, raw);
        ASSERT_EQ(reconstructed.status, Status::ThreeKernels);
        ASSERT_EQ(reconstructed.active_components, 3u);
        expect_certificate(reconstructed, raw.size());
        const auto components = std::span{reconstructed.components}.first(reconstructed.active_components);
        // A separate raw-basis inversion with the low-tail CDF expanded
        // in a power series gives the following two right shoulders.
        const double shoulder = raw == blocks.front() ? .005662499888567254 : .005673420228102226;
        expect_relative(components[2].local_mean, shoulder, 1e-9);
        EXPECT_GT(components[1].local_mean, raw[1] / raw[0]);
        EXPECT_LT(components[0].local_mean, components[1].local_mean);
        EXPECT_LT(components[1].local_mean, components[2].local_mean);

        ExactBlock primary{};
        for (const auto& component : components)
        {
            EXPECT_GT(component.weight, 0.);
            EXPECT_GT(component.width, 0.);
            EXPECT_GT(component.local_mean, component.width);
            EXPECT_GT(1 - component.local_mean, component.width);
            const auto integrated = exact_kernel(Kernel::Beta, component.weight, component.local_mean, component.width);
            expect_relative(component.physical_mean_kg, Rational(kg(integrated) / integrated[0]).convert_to<double>(),
                512 * epsilon);
            for (std::size_t k = 0; k < raw.size(); ++k)
                primary[k] += integrated[k];
        }

        ExactBlock secondary{};
        Rational secondary_kg = 0;
        const auto rule = build_eqmom_quadrature(schema, expanded_block(raw), {{reconstructed}});
        ASSERT_EQ(rule.points.size(), 12u);
        for (const auto& point : rule.points)
        {
            EXPECT_GT(point.weight, 0.);
            EXPECT_FALSE(point.is_dirac);
            EXPECT_GT(point.local_coordinate, 0.);
            EXPECT_LT(point.local_coordinate, 1.);
            EXPECT_GT(point.physical_mass_kg, lower);
            EXPECT_LT(point.physical_mass_kg, upper);
            EXPECT_LT(point.local_coordinate, .1);
            const auto point_moments = exact_kernel(Kernel::Beta, point.weight, point.local_coordinate, 0.);
            secondary_kg += Rational(point.weight) * Rational(point.physical_mass_kg);
            for (std::size_t k = 0; k < raw.size(); ++k)
                secondary[k] += point_moments[k];
        }
        for (std::size_t k = 0; k < raw.size(); ++k)
        {
            SCOPED_TRACE(k);
            expect_relative(primary[k].convert_to<double>(), raw[k], 512 * epsilon);
            expect_relative(secondary[k].convert_to<double>(), raw[k], 512 * epsilon);
        }
        const double expected_kg = kg(exact_block(raw)).convert_to<double>();
        expect_relative(kg(primary).convert_to<double>(), expected_kg, 512 * epsilon);
        expect_relative(secondary_kg.convert_to<double>(), expected_kg, 512 * epsilon);
    }

    const auto& raw = blocks.front();
    const auto base = invert_eqmom_segment(schema, 0, raw);
    ASSERT_EQ(base.status, Status::ThreeKernels);
    for (const double perturbation : {-1e-8, 1e-8})
    {
        auto moved = raw;
        moved[4] *= 1 + perturbation;
        const auto fit = invert_eqmom_segment(schema, 0, moved);
        ASSERT_EQ(fit.status, Status::ThreeKernels);
        ASSERT_EQ(fit.active_components, 3u);
        for (std::size_t k = 0; k < fit.active_components; ++k)
        {
            SCOPED_TRACE(k);
            expect_relative(fit.components[k].width, base.components[k].width, 1e-3);
            expect_relative(fit.components[k].local_mean, base.components[k].local_mean, 1e-3);
        }
    }
}

TEST(EqmomCenteredInversionTest, InfeasibleMovingMarginsRetainTheReflectedAtomicLimit)
{
    const auto schema =
        conditioning_schema(Kernel::Beta, EqmomCoordinateKind::CubeRootPhysicalMass, 0., 2, centered_versions);
    // At u=0 the two margins require a diagonal above .507 and below .378.
    // The binomial reflection of both dyadic blocks is exact.
    constexpr double p = .25, q = .078125, r = 0x1.d3b17cp-6;
    const auto pair = [&](double fourth)
    {
        const std::array left{1., p, q, r, fourth};
        const std::array right{1., 1 - p, 1 - 2 * p + q, 1 - 3 * p + 3 * q - r, 1 - 4 * p + 6 * q - 4 * r + fourth};
        return std::array{invert_eqmom_segment(schema, 0, left), invert_eqmom_segment(schema, 0, right)};
    };
    const auto center = pair(0x1.845b33c5f5p-7);
    const auto edge = pair(0x1.845b33c5ff8p-7);
    for (std::size_t side : {0u, 1u})
    {
        ASSERT_EQ(center[side].status, Status::ThreeKernels);
        ASSERT_EQ(edge[side].status, Status::ThreeKernels);
        expect_certificate(center[side], 5);
        expect_certificate(edge[side], 5);
        for (std::size_t k = 0; k < 3; ++k)
        {
            const auto& a = center[side].components[k];
            const auto& b = edge[side].components[k];
            expect_relative(a.width, b.width, 5e-10);
            expect_relative(a.local_mean, b.local_mean, 5e-10);
            expect_relative(a.weight, b.weight, 5e-10);
        }
    }
    EXPECT_EQ(center[0].components[1].local_mean, p);
    EXPECT_EQ(center[1].components[1].local_mean, 1 - p);
    EXPECT_EQ(edge[0].components[1].local_mean, p);
    EXPECT_EQ(edge[1].components[1].local_mean, 1 - p);
    for (std::size_t k = 0; k < 3; ++k)
    {
        const auto& left = edge[0].components[k];
        const auto& right = edge[1].components[2 - k];
        EXPECT_EQ(left.width, 0.);
        EXPECT_EQ(right.width, left.width);
        EXPECT_EQ(right.weight, left.weight);
        EXPECT_EQ(right.local_mean, 1 - left.local_mean);
    }
}

TEST(EqmomCenteredInversionTest, PositiveWidthDiagonalClampIsContinuous)
{
    const auto schema = cubic_beta_schema();
    constexpr double mean = .125 + .75 * 0x1p-21;
    const auto fit = [&](double width)
    {
        const auto raw = rounded_mixture({Kernel::Beta, .125, .875, 1 - 0x1p-21, width}, 1.);
        return invert_eqmom_segment(schema, 0, raw);
    };
    // Vary only the width at fixed mean. Follow the left pin until
    // the center primary first reaches the mixture mean.
    double lo = .002, hi = .0024;
    ASSERT_GT(fit(lo).components[1].local_mean, mean);
    ASSERT_EQ(fit(hi).components[1].local_mean, mean);
    for (int i = 0; i < 32; ++i)
    {
        const double mid = .5 * (lo + hi);
        const auto trial = fit(mid);
        ASSERT_EQ(trial.status, Status::ThreeKernels);
        (trial.components[1].local_mean > mean ? lo : hi) = mid;
    }
    const auto left = fit(lo), center = fit(hi);
    ASSERT_EQ(left.status, Status::ThreeKernels);
    ASSERT_EQ(center.status, Status::ThreeKernels);
    EXPECT_GT(left.components[1].local_mean, mean);
    EXPECT_EQ(center.components[1].local_mean, mean);
    for (std::size_t k = 0; k < 3; ++k)
    {
        const auto& a = left.components[k];
        const auto& b = center.components[k];
        EXPECT_GT(a.width, 0.);
        expect_relative(a.width, b.width, 5e-10);
        expect_relative(a.local_mean, b.local_mean, 5e-10);
        expect_relative(a.weight, b.weight, 5e-10);
    }
}

TEST(EqmomCenteredInversionTest, WidthStopsAtFirstDipOfTheLowerEndpointShape)
{
    const auto schema = cubic_beta_schema();
    ExactBlock moments{};
    for (const auto [weight, x] :
        {std::pair{146. / 256, 4. / 256}, std::pair{69. / 256, 43. / 256}, std::pair{41. / 256, 121. / 256}})
    {
        const auto atom = exact_kernel(Kernel::Beta, weight, x, 0.);
        for (std::size_t k = 0; k < moments.size(); ++k)
            moments[k] += atom[k];
    }
    const Rational limit = (moments[2] - moments[1] * moments[1]) / (moments[1] - moments[2]);
    // Raw-basis inversion of Beta rising factorials. The left pin reaches
    // shape one when the smaller two-node root reaches 4*sigma/3.
    const auto clearance = [&](Rational u, bool pinned) -> Rational
    {
        const Rational s = u * limit;
        const Rational p = moments[1];
        const Rational q = (1 + s) * moments[2] - s * p;
        const Rational r = (1 + s) * (1 + 2 * s) * moments[3] - 3 * s * q - 2 * s * s * p;
        const Rational f =
            (1 + s) * (1 + 2 * s) * (1 + 3 * s) * moments[4] - 6 * s * r - 11 * s * s * q - 6 * s * s * s * p;
        const Rational v = q - p * p, third = r - 3 * p * q + 2 * p * p * p;
        if (pinned)
        {
            const Rational d = p - 4 * s / 3;
            return d * (d + third / v) - v;
        }
        // The mean-pinned shoulders solve the orthogonality equations for
        // (X-p)(X-x0)(X-x2). Evaluate their quadratic at sigma.
        const Rational fourth = f - 4 * p * r + 6 * p * p * q - 3 * p * p * p * p;
        const Rational d = p - s;
        return d * (d + third / v) - fourth / v + (third / v) * (third / v);
    };
    constexpr double lo = .0996190208948, hi = .0996190208949;
    ASSERT_GT(clearance(lo, true), 0);
    ASSERT_LT(clearance(hi, true), 0);
    ASSERT_LT(clearance(.11, false), 0);
    ASSERT_GT(clearance(.12, false), 0);
    // The reference CDF exceeds the attainable tail throughout the first
    // interval, so the target is the first exit itself.
    const auto width = [&](double u) { return limit.convert_to<double>() * u / std::pow(1 + std::pow(.85, -8), .125); };
    const auto fit = invert_eqmom_segment(schema, 0, rounded_block(moments));
    ASSERT_EQ(fit.status, Status::ThreeKernels);
    expect_certificate(fit, 5);
    EXPECT_GT(fit.components[0].width, width(lo));
    EXPECT_LT(fit.components[0].width, width(hi));
}

TEST(EqmomCenteredInversionTest, AtomicPinMustResolveAboveThePhysicalCut)
{
    auto spec = beta(1., 1. + 0x1p-16, 2, 4);
    spec.coordinate = EqmomCoordinateKind::CubeRootPhysicalMass;
    const auto schema = family({spec}, 1., Lower::ClosedPhysicalMinimum, centered_versions);
    // The positive-width pins round onto the lower kg cut. With the larger
    // upper clearance, halving the atomic margin finds a distinct kg node.
    const auto fit = [&](double clearance)
    {
        ExactBlock raw{};
        for (const auto [weight, x] :
            {std::pair{13. / 16., 0.}, std::pair{5. / 32., .75}, std::pair{1. / 32., 1. - clearance}})
        {
            const auto atom = exact_kernel(Kernel::Beta, weight, x, 0.);
            for (std::size_t k = 0; k < raw.size(); ++k)
                raw[k] += atom[k];
        }
        return invert_eqmom_segment(schema, 0, rounded_block(raw));
    };
    EXPECT_EQ(fit(0x1p-30).status, Status::NoAdmissibleWidth);
    const auto atomic = fit(3 * 0x1p-30);
    ASSERT_EQ(atomic.status, Status::ThreeKernels);
    expect_certificate(atomic, 5);
    for (const auto& node : std::span{atomic.components}.first(atomic.active_components))
    {
        EXPECT_EQ(node.width, 0.);
        EXPECT_GT(node.weight, 0.);
        EXPECT_GT(node.physical_mean_kg, spec.lower_mass_kg);
        EXPECT_LT(node.physical_mean_kg, spec.upper_mass_kg);
    }
}

void check_annular_overlap_witness(const std::array<double, 10>& raw, double gas_moles, double expected_span,
    double expected_dissolution_count, double expected_mass_squared)
{
    // The captured source fixture has the same cuts, cubic coordinates, and H2
    // molar mass. Move the Gamma lower cut to its Step 12 overlap edge.
    const auto base = eqmom_test::annular_source_schema();
    const auto catalog = std::make_shared<const SpeciesCatalog>(base.catalog());
    const EqmomPopulationSchema schema{catalog, catalog->fingerprint(), base.population(), PhaseBinding{},
        base.mass_scale_kg(), {{7, 1.}}, make_eqmom_overlapping_segments(base.segments()[0], base.segments()[1]),
        base.lower_boundary_policy(), base.upper_boundary_policy(), centered_versions};
    const std::array stock{gas_moles};
    const double number = raw[0];
    const EqmomExpandedMoments expanded{{raw.begin(), raw.end()}};
    const auto compact = eqmom_pack_moments(schema, number, stock, expanded);
    const auto recovered = eqmom_unpack_moments(schema, number, stock, compact);
    EXPECT_EQ(eqmom_pack_moments(schema, number, stock, recovered), compact);
    expect_block(recovered.moments, expanded.moments);
    EXPECT_EQ(invert_eqmom_segment(schema, 0, expanded.segment(schema, 0)).status, Status::ThreeKernels);

    const auto inversion = invert_eqmom_moments(schema, recovered);
    const auto& fit = inversion.segments[0];
    ASSERT_EQ(fit.status, Status::ThreeKernels);
    ASSERT_EQ(fit.active_components, 3u);
    ASSERT_TRUE(inversion.valid());
    const auto block = recovered.segment(schema, 0);
    expect_certificate(fit, block.size());
    const auto components = std::span{fit.components}.first(fit.active_components);
    const double sigma = components[0].width;
    ASSERT_GT(sigma, 0.);
    EXPECT_LT(components[0].local_mean, components[1].local_mean);
    EXPECT_LT(components[1].local_mean, components[2].local_mean);
    expect_relative(components[2].local_mean - components[0].local_mean, expected_span, 1e-9);

    // Freeze the local coordinate inferred from the original PRE CDF and
    // first-half count balance (~217481 dissolved bubbles).
    constexpr double dissolution_cut = 8.86194073035341e-6;
    const double overlap_edge = eqmom_coordinate_detail::EqmomSegmentCoordinate{schema, 0}.physical_mass_kg_to_local(
        schema.segments()[1].lower_mass_kg);
    using Binary64 = boost::math::policies::policy<boost::math::policies::promote_double<false>>;
    ExactBlock primary{};
    Sum dissolution_count, overlap_count;
    std::ostringstream nodes, weights, alphas;
    nodes << std::setprecision(17);
    weights << std::setprecision(17);
    alphas << std::setprecision(17);
    for (const auto& component : components)
    {
        EXPECT_GT(component.weight, 0.);
        EXPECT_EQ(component.width, sigma);
        const double x = component.local_mean, alpha = x / sigma, beta_shape = (1 - x) / sigma;
        EXPECT_GE(alpha, 2.);
        EXPECT_GE(beta_shape, 2.);
        const auto moments = exact_kernel(Kernel::Beta, component.weight, x, sigma);
        for (std::size_t k = 0; k < block.size(); ++k)
            primary[k] += moments[k];
        dissolution_count += component.weight * boost::math::ibeta(alpha, beta_shape, dissolution_cut, Binary64{});
        overlap_count += component.weight * boost::math::ibetac(alpha, beta_shape, overlap_edge, Binary64{});
        nodes << x << ' ';
        weights << component.weight << ' ';
        alphas << alpha << ' ';
    }
    expect_block(rounded_block(primary), block, 1e-14);
    EXPECT_LT(std::ranges::max(fit.relative_moment_errors), 1e-14);
    EXPECT_LT(fit.relative_mass_error, 1e-14);
    EXPECT_EQ(overlap_count.value(), 0.);

    const auto rule = build_eqmom_quadrature(schema, recovered, inversion);
    ASSERT_EQ(rule.segment(0).size(), 12u);
    Sum mass_squared;
    for (const auto& point : rule.segment(0))
    {
        EXPECT_LT(point.physical_mass_kg, schema.segments()[1].lower_mass_kg);
        mass_squared += point.weight * point.physical_mass_kg * point.physical_mass_kg;
    }
    // Independent raw-basis deconvolution, a power series for the lower
    // incomplete Beta integral and the binomial expansion of (b+aX)^6.
    expect_relative(dissolution_count.value(), expected_dissolution_count, 1e-9);
    expect_relative(mass_squared.value(), expected_mass_squared, 1e-9);

    const auto record = [](const char* key, double value)
    {
        std::ostringstream stream;
        stream << std::setprecision(17) << value;
        ::testing::Test::RecordProperty(key, stream.str());
    };
    ::testing::Test::RecordProperty("local_nodes", nodes.str());
    ::testing::Test::RecordProperty("weights", weights.str());
    ::testing::Test::RecordProperty("alpha", alphas.str());
    record("max_raw_error", std::ranges::max(fit.relative_moment_errors));
    record("kg_error", fit.relative_mass_error);
    record("sigma", sigma);
    record("overlap_count", overlap_count.value());
    record("fixed_cut_dissolution_count", dissolution_count.value());
    record("S_m_squared_kg2", mass_squared.value());
}

TEST(EqmomCenteredInversionTest, Step12OverlapPredecessorHasNoPhantom)
{
    // PRE and MOLES for node 5440 in the Step 12 witness at source depth 12.
    check_annular_overlap_witness({29082496710.468906, 61130274.811882138, 183459.45887683806, 715.9496986588922,
                                      4.0482375977818776, 0, 0, 0, 0, 0},
        4.854200586840432e-08, .01993707730537613, 29859.45193937619, 2.6954367742401067e-30);
}

TEST(EqmomCenteredInversionTest, Step12OverlapFirstHalfHasNoPhantom)
{
    // The physical post-film block before Beta reduction, after native mass recovery.
    check_annular_overlap_witness({29096038553.461323, 61134356.854991592, 183526.09203465356, 716.35904041733625,
                                      4.0506687014542297, 6.7458152290380645e-07, 2.2559250316017746e-05,
                                      0.00075947325317586318, 0.025734156171401817, 0.87747400597704395},
        4.856005810236164e-08, .019973829064607394, 30459.42483333426, 2.7001992638214136e-30);
}

TEST(EqmomCenteredInversionTest, Step12OverlapFullStepHasNoPhantom)
{
    // The physical post-film Beta block from the Hermite check and the captured
    // Gamma block. Reconstruct H2 moles from both cubic mass contractions.
    check_annular_overlap_witness({29108950432.0361, 61138342.121594466, 183592.8334709988, 716.7686539029423,
                                      4.053100794934759, 1.3491628606535735e-06, 4.511851445298064e-05,
                                      0.0015189476361255518, 0.051468372843103551, 1.7549508229029742},
        4.857805231859145e-08, .020009885868378752, 31048.86839642203, 2.704905712259399e-30);
}

TEST(EqmomCenteredInversionTest, SeparatedCubicBetaModesRetainTheirResolvedUpperTail)
{
    using enum EqmomCoordinateKind;
    const auto schema = conditioning_schema(Kernel::Beta, CubeRootPhysicalMass, 0, 2, centered_versions);
    // Beta(6,26) and Beta(26,6) have modes at 1/6 and 5/6, and the latter puts
    // over four fifths of its mass above .75. Both component counts are resolved.
    constexpr ConditioningCase mixture{Kernel::Beta, .1875, .8125, .375, .03125};
    const auto raw = rounded_mixture(mixture, 1.);
    const auto fit = invert_eqmom_segment(schema, 0, raw);
    ASSERT_EQ(fit.status, Status::TwoKernels);
    ASSERT_EQ(fit.active_components, 2u);
    expect_exact_forward(Kernel::Beta, CubeRootPhysicalMass, 0, raw, fit);
    const auto& upper = fit.components[1];
    expect_relative(fit.components[0].local_mean, mixture.low, 1e-9);
    expect_relative(upper.local_mean, mixture.high, 1e-9);
    expect_relative(upper.weight, 1 - mixture.low_fraction, 1e-9);
    expect_relative(upper.width, mixture.width, 1e-9);
    EXPECT_GT(
        upper.weight * boost::math::ibetac(upper.local_mean / upper.width, (1 - upper.local_mean) / upper.width, .75),
        .5);
}

TEST(EqmomCenteredInversionTest, FarMinoritySaturatesEvenInsideTheFractionRamp)
{
    const auto schema = cubic_beta_schema();
    for (const double fraction : {0x1p-16, .0005})
    {
        const ConditioningCase mixture{Kernel::Beta, .125, .875, 1 - fraction, .01};
        const auto raw = rounded_mixture(mixture, 1.);
        ASSERT_GT(mixture.high - raw[1], 12 * std::sqrt(raw[2] - raw[1] * raw[1]));
        const auto fit = invert_eqmom_segment(schema, 0, raw);
        ASSERT_EQ(fit.status, Status::ThreeKernels);
        EXPECT_LT(fit.components[2].local_mean - fit.components[0].local_mean, mixture.high - mixture.low);
        expect_exact_forward(Kernel::Beta, EqmomCoordinateKind::CubeRootPhysicalMass, 0, raw, fit);
    }
}

TEST(EqmomBetaReductionTest, QuadraticMatchesIndependentBetaIntegralsAcrossWidthsAndOffsets)
{
    using enum EqmomCoordinateKind;
    for (const double alpha : {0., 1., 0x1p10, 0x1p20})
    {
        const auto schema = conditioning_schema(Kernel::Beta, CubeRootPhysicalMass, alpha, 2, centered_versions);
        for (const double width : {0x1p-30, 0x1p-16, 0x1p-6, .25, 1., 16., 0x1p20})
        {
            SCOPED_TRACE(::testing::Message() << "alpha " << alpha << " width " << width);
            const auto exact = exact_kernel(Kernel::Beta, 1, .375, width);
            const auto expanded = expanded_block(rounded_block(exact));
            const auto native =
                moles(oracle_mass(Kernel::Beta, CubeRootPhysicalMass, alpha, exact).convert_to<double>());
            const auto proposal = propose_eqmom_mass_preserving_beta1(schema, 1, native, expanded, 0, reduction_band);
            EXPECT_FALSE(proposal.candidate);
            EXPECT_TRUE(proposal.receipt.reason == ReductionReason::AlreadyOneKernel ||
                        proposal.receipt.reason == ReductionReason::InvalidPredecessor);
            // Near Jensen and the upper chord the rounded raw orders
            // determine the width only to O(epsilon / width) and O(epsilon * width).
            expect_relative(proposal.receipt.width, width, 256 * epsilon * std::max(width, 1 / width));
        }
    }
    // At p=1/8 and sigma=5/4 the t-polynomial's linear coefficient
    // is negative, and the Jensen excess is below the upper deficit.
    const auto schema = conditioning_schema(Kernel::Beta, CubeRootPhysicalMass, 0, 2, centered_versions);
    const auto raw = rounded_block(exact_kernel(Kernel::Beta, 1, .125, 1.25));
    const auto result =
        propose_eqmom_mass_preserving_beta1(schema, 1, moles(raw[3]), expanded_block(raw), 0, reduction_band);
    expect_relative(result.receipt.width, 1.25, 512 * epsilon);
    EXPECT_FALSE(result.candidate);
}

TEST(EqmomBetaReductionTest, JensenAndBernoulliBoundariesDeclineWithExactFirstMomentEvidence)
{
    using enum EqmomCoordinateKind;
    const auto schema = conditioning_schema(Kernel::Beta, CubeRootPhysicalMass, 0, 2, centered_versions);
    const auto reason_for = [&](const ExactBlock& exact)
    {
        const auto expanded = expanded_block(rounded_block(exact));
        const auto native = moles(exact[3].convert_to<double>());
        const auto proposal =
            propose_eqmom_mass_preserving_beta1(schema, expanded.moments[0], native, expanded, 0, reduction_band);
        EXPECT_FALSE(proposal.candidate);
        return proposal.receipt;
    };
    const auto lower = reason_for(exact_kernel(Kernel::Beta, 1, .375, 0));
    EXPECT_EQ(lower.reason, ReductionReason::LowerJensenBoundary);
    EXPECT_EQ(lower.relative_first_moment_error, 0.);

    // These stored doubles give round(N * round(M1/N)) one ULP below M1.
    constexpr double count = 1.5, first = 0x1.ccccccccccccdp-2;
    ExactBlock incompatible{Rational(count), Rational(first)};
    const Rational p = Rational(first) / Rational(count);
    for (std::size_t k = 2; k < incompatible.size(); ++k)
        incompatible[k] = incompatible[k - 1] * p;
    const auto shifted_dirac = reason_for(incompatible);
    EXPECT_EQ(shifted_dirac.predecessor_status, Status::Dirac);
    EXPECT_EQ(shifted_dirac.reason, ReductionReason::DiracFirstMomentChanged);
    EXPECT_GT(shifted_dirac.relative_first_moment_error, 0.);

    const auto upper = reason_for({1, Rational(3) / 8, Rational(3) / 8, Rational(3) / 8, Rational(3) / 8});
    EXPECT_EQ(upper.reason, ReductionReason::UpperBernoulliLimit);
    EXPECT_EQ(upper.width, 0.);
    const auto nearly_upper = reason_for(exact_kernel(Kernel::Beta, 1, .375, 0x1p54));
    EXPECT_EQ(nearly_upper.reason, ReductionReason::UpperBernoulliLimit);
    EXPECT_EQ(nearly_upper.width, 0.);
    const auto beyond_upper = reason_for({1, Rational(3) / 8, Rational(3) / 8, Rational(1) / 2, Rational(1) / 2});
    EXPECT_EQ(beyond_upper.reason, ReductionReason::InfeasibleMass);

    const auto owned = conditioning_schema(Kernel::Beta, CubeRootPhysicalMass, 1, 2, centered_versions);
    const auto endpoint =
        propose_eqmom_mass_preserving_beta1(owned, 1, moles(1), expanded_block({1, 0, 0, 0, 0}), 0, reduction_band);
    EXPECT_EQ(endpoint.receipt.predecessor_status, Status::EndpointDirac);
    EXPECT_EQ(endpoint.receipt.reason, ReductionReason::LowerJensenBoundary);
    EXPECT_FALSE(endpoint.candidate);
}

TEST(EqmomBetaReductionTest, ResolvesTheMassRootBeforeNormalizingTinyCoordinatePowers)
{
    auto segment = beta(0, 0x1p600, 2, 3);
    segment.coordinate = EqmomCoordinateKind::CubeRootPhysicalMass;
    const auto schema = family({segment}, 1, Lower::OpenZero, centered_versions);
    constexpr double count = 0x1p700, mean = 0x1p-400, width = 0x1p-402;
    const auto exact = exact_kernel(Kernel::Beta, count, mean, width);
    const auto raw = rounded_block(exact);
    ASSERT_GT(raw[4], 0.);
    ASSERT_EQ(raw[3] / count, 0.);
    const auto native = moles((exact[3] * Rational(0x1p600)).convert_to<double>());
    const auto result =
        propose_eqmom_mass_preserving_beta1(schema, count, native, expanded_block(raw), 0, reduction_band);
    EXPECT_EQ(result.receipt.reason, ReductionReason::AlreadyOneKernel);
    expect_relative(result.receipt.width, width, 512 * epsilon);
    EXPECT_FALSE(result.candidate);
}

TEST(EqmomBetaReductionTest, AtomicPairSharingUniformMassAndMeanIsNotAOneKernelCandidate)
{
    using enum EqmomCoordinateKind;
    const auto schema = conditioning_schema(Kernel::Beta, CubeRootPhysicalMass, 0, 2, centered_versions);
    // Equal weights at 1/2 +/- 1/sqrt(12) have rational moments
    // through degree four, including the same cubic kg as the uniform.
    const ExactBlock atoms{1, Rational(1) / 2, Rational(1) / 3, Rational(1) / 4, Rational(7) / 36};
    const auto uniform = exact_kernel(Kernel::Beta, 1, .5, .5);
    EXPECT_EQ(atoms[1], uniform[1]);
    EXPECT_EQ(atoms[3], uniform[3]);
    EXPECT_EQ(Rational(uniform[4] - atoms[4]), Rational(1) / 180);
    const auto result = propose_eqmom_mass_preserving_beta1(
        schema, 1, moles(.25), expanded_block(rounded_block(atoms)), 0, reduction_band);
    EXPECT_EQ(result.receipt.predecessor_status, Status::AtomicPair);
    EXPECT_EQ(result.receipt.reason, ReductionReason::AtomicPair);
    EXPECT_FALSE(result.candidate);
}

TEST(EqmomBetaReductionTest, AppliesUnimodalityBetweenPrimaryAndDefectGates)
{
    using enum EqmomCoordinateKind;
    const auto schema = conditioning_schema(Kernel::Beta, CubeRootPhysicalMass, 0, 2, centered_versions);
    const auto get = [&](ConditioningCase test, EqmomBetaReductionPolicy policy = reduction_band)
    {
        const auto block = rounded_mixture(test, 1);
        auto result = propose_eqmom_mass_preserving_beta1(schema, 1, moles(block[3]), expanded_block(block), 0, policy);
        EXPECT_FALSE(result.candidate);
        return result.receipt;
    };
    const auto central = get(reduction_mixture(.6, 0x1p-6, 0x1p-7));
    EXPECT_EQ(central.reason, ReductionReason::CentralDefect);
    EXPECT_LT(central.raw_defect, reduction_band.maximum_raw_defect);
    EXPECT_GT(central.central_defect, reduction_band.maximum_central_defect);

    const auto separate = get({Kernel::Beta, .25, .75, .375, .03125});
    EXPECT_EQ(separate.reason, ReductionReason::BetweenPrimaryFraction);
    EXPECT_GT(separate.between_primary_fraction, reduction_band.maximum_between_primary_fraction);

    const auto three = get({Kernel::Beta, .125, .5, .375, .5});
    EXPECT_EQ(three.predecessor_status, Status::ThreeKernels);
    EXPECT_EQ(three.reason, ReductionReason::InvalidPredecessor);

    // The resolved bimodal control has an equivalent one-kernel upper
    // shape of about .691 when matching its cubic mass.
    const auto shaped = get({Kernel::Beta, .1875, .8125, .375, .03125});
    EXPECT_EQ(shaped.predecessor_status, Status::TwoKernels);
    EXPECT_EQ(shaped.reason, ReductionReason::NonUnimodal);
    EXPECT_LE(std::min(shaped.lambda, shaped.nu), 1.);

    const auto ambiguous = get({Kernel::Beta, .03125, .25, .5, 1.});
    EXPECT_EQ(ambiguous.predecessor_status, Status::AmbiguousWidth);
    EXPECT_EQ(ambiguous.reason, ReductionReason::InvalidPredecessor);
}

TEST(EqmomBetaReductionTest, CertifiesUnresolvedAnnularTransportStocksOnBothSidesOfPacking)
{
    constexpr double lower = 1.8185412232057999e-22, upper = 4.38038928024053e-14;
    auto left = beta(lower, upper, 2, 4);
    auto right = tail(upper, 2, 4);
    left.coordinate = right.coordinate = EqmomCoordinateKind::CubeRootPhysicalMass;
    const auto catalog = std::make_shared<const SpeciesCatalog>(
        std::vector<SpeciesDefinition>{{7, "hydrogen", .002, {{"H", 2}}, {SpeciesPhase::Dispersed}}});
    const EqmomPopulationSchema schema{catalog, catalog->fingerprint(), "bubbles", PhaseBinding{},
        2.1412823857697685e-21, {{7, 1.}}, {left, right}, Lower::ClosedPhysicalMinimum, Upper::Unbounded,
        centered_versions};
    struct Fixture
    {
        std::array<double, 5> before;
        double packed_cubic, moles;
    };
    for (const auto& fixture :
        {Fixture{{33011299292402.633, 68232435193.444458, 142411971.34592256, 300115.60465205018, 638.52362507384703},
             300115.60465205036, 3.6095944849125384e-05},
            Fixture{
                {2241791248579.9243, 4580028019.3620243, 9450297.3741350528, 19691.770829644032, 41.432814853592376},
                19691.770829644036, 2.4039140832000733e-06}})
    {
        const auto number = fixture.before[0];
        const std::array native{fixture.moles};
        auto transported = expanded_block(fixture.before);
        transported.moments.resize(schema.total_moment_width());
        const auto before = eqmom_pack_moments(schema, number, native, transported);
        const auto canonical = eqmom_unpack_moments(schema, number, native, before);
        ASSERT_EQ(canonical.segment(schema, 0)[3], fixture.packed_cubic);
        for (const auto* stock : {static_cast<const EqmomExpandedMoments*>(&transported), &canonical})
        {
            SCOPED_TRACE(number);
            const auto proposal =
                propose_eqmom_mass_preserving_beta1(schema, number, native, *stock, 0, reduction_band);
            EXPECT_EQ(proposal.receipt.predecessor_status, Status::IllConditioned);
            ASSERT_EQ(proposal.receipt.reason, ReductionReason::Accepted);
            ASSERT_TRUE(proposal.candidate);
            EXPECT_LE(proposal.receipt.between_primary_fraction, reduction_band.maximum_between_primary_fraction);
            EXPECT_LT(proposal.receipt.raw_defect, 1e-10);
            EXPECT_LE(proposal.receipt.relative_mass_error, 512 * epsilon);
            EXPECT_LE(std::abs(proposal.receipt.signed_mass_identity_error), 512 * epsilon);
            const auto& candidate = *proposal.candidate;
            const auto recovered = eqmom_unpack_moments(schema, number, native, candidate.compact);
            EXPECT_EQ(recovered.moments, candidate.expanded.moments);
            EXPECT_EQ(recovered.segment(schema, 0)[0], number);
            EXPECT_EQ(recovered.segment(schema, 0)[1], fixture.before[1]);
            EXPECT_TRUE(std::ranges::equal(recovered.segment(schema, 1), stock->segment(schema, 1)));
            const auto inversion = invert_eqmom_moments(schema, recovered);
            ASSERT_EQ(inversion.segments[0].status, Status::OneKernel);
            const auto rule = build_eqmom_quadrature(schema, recovered, inversion);
            ASSERT_EQ(rule.points.size(), 4u);
            for (const auto& point : rule.points)
            {
                EXPECT_GT(point.weight, 0.);
                EXPECT_GT(point.physical_mass_kg, lower);
                EXPECT_LT(point.physical_mass_kg, upper);
            }
        }
    }
}

TEST(EqmomBetaReductionTest, RejectsUnresolvedRealizabilityAndWideWidthClusters)
{
    const auto schema =
        conditioning_schema(Kernel::Beta, EqmomCoordinateKind::CubeRootPhysicalMass, 0, 2, centered_versions);
    const auto propose = [&](const auto& block)
    {
        const EqmomExpandedMoments expanded{{block.begin(), block.end()}};
        return propose_eqmom_mass_preserving_beta1(schema, 1., moles(block[3]), expanded, 0, reduction_band);
    };

    const auto merged = rounded_mixture({Kernel::Beta, .5 - 0x1p-20, .5 + 0x1p-20, .25, 0.}, 1.);
    const auto unresolved = propose(merged);
    EXPECT_EQ(unresolved.receipt.predecessor_status, Status::IllConditioned);
    EXPECT_EQ(unresolved.receipt.reason, ReductionReason::InvalidPredecessor);
    EXPECT_FALSE(unresolved.candidate);

    auto tangent = analytical_moments(Kernel::Beta, {{.5, .03125}, {.5, .25}}, 1.);
    tangent[4] = 0x1.a7e6a7b01772fp-5;
    const auto wide = propose(tangent);
    EXPECT_EQ(wide.receipt.predecessor_status, Status::IllConditioned);
    EXPECT_EQ(wide.receipt.reason, ReductionReason::InvalidPredecessor);
    EXPECT_FALSE(wide.candidate);

    auto corrupted = merged;
    corrupted[4] = 0.;
    const auto nonrealizable = propose(corrupted);
    EXPECT_EQ(nonrealizable.receipt.predecessor_status, Status::InconsistentRank);
    EXPECT_FALSE(nonrealizable.candidate);
}

TEST(EqmomBetaReductionTest, CertifiesAnAmbiguousWidthClusterFromNativeDensityRecovery)
{
    auto segment = beta(1.8185412232057999e-22, 4.38038928024053e-14, 2, 4);
    segment.coordinate = EqmomCoordinateKind::CubeRootPhysicalMass;
    const auto schema = family({segment}, 2.1412823857697685e-21, Lower::ClosedPhysicalMinimum, centered_versions);
    const std::array raw{
        1468896247812.1138, 3000914699.3677025, 6191855.237452222, 12901.794815204712, 27.145638797074508};
    const auto native = moles(eqmom_coordinate_detail::EqmomSegmentCoordinate{schema, 0}.segment_mass_kg(raw));
    const auto proposal =
        propose_eqmom_mass_preserving_beta1(schema, raw[0], native, expanded_block(raw), 0, reduction_band);
    EXPECT_EQ(proposal.receipt.predecessor_status, Status::AmbiguousWidth);
    ASSERT_EQ(proposal.receipt.reason, ReductionReason::Accepted);
    ASSERT_TRUE(proposal.candidate);
    EXPECT_LE(proposal.receipt.relative_mass_error, 512 * epsilon);
    const auto& updated = proposal.candidate->expanded;
    const auto inversion = invert_eqmom_moments(schema, updated);
    ASSERT_EQ(inversion.segments.front().status, Status::OneKernel);
    EXPECT_EQ(updated.moments.front(), raw[0]);
    EXPECT_EQ(updated.moments[1], raw[1]);
    EXPECT_EQ(build_eqmom_quadrature(schema, updated, inversion).points.size(), 4u);
}

TEST(EqmomBetaReductionTest, InclusiveThresholdsRejectTheAdjacentLowerDouble)
{
    using enum EqmomCoordinateKind;
    using Policy = EqmomBetaReductionPolicy;
    using Receipt = EqmomBetaReductionReceipt;
    const auto schema = conditioning_schema(Kernel::Beta, CubeRootPhysicalMass, 0, 2, centered_versions);
    const auto prior = rounded_mixture(reduction_mixture(), 1);
    const auto propose = [&](Policy policy)
    { return propose_eqmom_mass_preserving_beta1(schema, 1, moles(prior[3]), expanded_block(prior), 0, policy); };
    const auto accepted = propose(reduction_band);
    ASSERT_EQ(accepted.receipt.reason, ReductionReason::Accepted);
    ASSERT_TRUE(accepted.candidate);
    struct Threshold
    {
        double Policy::* limit;
        double Receipt::* bound;
        ReductionReason decline;
    };
    for (const auto& threshold : {Threshold{&Policy::maximum_between_primary_fraction,
                                      &Receipt::between_primary_fraction, ReductionReason::BetweenPrimaryFraction},
             Threshold{&Policy::maximum_raw_defect, &Receipt::raw_defect, ReductionReason::RawDefect},
             Threshold{&Policy::maximum_central_defect, &Receipt::central_defect, ReductionReason::CentralDefect}})
    {
        const double value = accepted.receipt.*threshold.bound;
        ASSERT_GT(value, 0.);
        auto policy = reduction_band;
        policy.*threshold.limit = value;
        EXPECT_EQ(propose(policy).receipt.reason, ReductionReason::Accepted);
        policy.*threshold.limit = std::nextafter(value, infinity);
        EXPECT_EQ(propose(policy).receipt.reason, ReductionReason::Accepted);
        policy.*threshold.limit = std::nextafter(value, 0.);
        const auto declined = propose(policy);
        EXPECT_EQ(declined.receipt.reason, threshold.decline);
        EXPECT_FALSE(declined.candidate);
    }
}

TEST(EqmomBetaReductionTest, KeepsFamilyStocksAndSiblingOrdersThroughClosedLoop)
{
    using enum EqmomCoordinateKind;
    const auto catalog = make_catalog();
    auto left = beta(0, 1, 2, 3);
    left.coordinate = CubeRootPhysicalMass;
    const EqmomPopulationSchema schema{catalog, catalog->fingerprint(), "bubbles", PhaseBinding{}, .125,
        {{7, .5}, {3, .5}}, {left, tail(1, 1, 2)}, Lower::OpenZero, Upper::Unbounded, centered_versions};
    const auto prior = rounded_mixture(reduction_mixture(), 1);
    auto expanded = expanded_block(prior);
    append(expanded, analytical_moments(Kernel::ShiftedGamma, {{.25, .25}}, .0625, 3));
    const auto original = expanded.moments;
    constexpr double number = 1.25;
    const double total_mass =
        Rational(Rational(prior[3]) + Rational(.25) + Rational(.125) * Rational(.0625)).convert_to<double>();
    const std::array native{total_mass / 2, total_mass / 4};
    const auto proposal = propose_eqmom_mass_preserving_beta1(schema, number, native, expanded, 0, reduction_band);
    ASSERT_EQ(proposal.receipt.reason, ReductionReason::Accepted);
    ASSERT_TRUE(proposal.candidate);
    const auto& candidate = *proposal.candidate;
    EXPECT_EQ(expanded.moments, original);

    const auto packed = eqmom_pack_moments(schema, number, native, candidate.expanded);
    const auto recovered = eqmom_unpack_moments(schema, number, native, packed);
    EXPECT_EQ(recovered.moments, candidate.expanded.moments);
    EXPECT_EQ(packed.extra_scalars, candidate.compact.extra_scalars);
    const auto recovered_target = recovered.segment(schema, 0);
    EXPECT_EQ(recovered_target[0], prior[0]);
    EXPECT_EQ(recovered_target[1], prior[1]);
    EXPECT_EQ(recovered_target[0] + recovered.segment(schema, 1)[0], number);
    EXPECT_TRUE(std::ranges::equal(expanded.segment(schema, 1), recovered.segment(schema, 1)));
    EXPECT_EQ(proposal.receipt.relative_count_error, 0.);
    EXPECT_EQ(proposal.receipt.relative_first_moment_error, 0.);
    EXPECT_LE(proposal.receipt.relative_mass_error, 512 * epsilon);
    EXPECT_LE(std::abs(proposal.receipt.signed_mass_identity_error), 512 * epsilon);

    const auto recovered_mass = oracle_mass(Kernel::Beta, CubeRootPhysicalMass, 0, exact_block(recovered_target));
    expect_relative(recovered_mass.convert_to<double>(), prior[3], 512 * epsilon);
    const auto sibling = recovered.segment(schema, 1);
    const Rational family_mass = recovered_mass + Rational(sibling[0]) + Rational(.125) * Rational(sibling[1]);
    expect_relative((family_mass / 2).convert_to<double>(), native[0], 512 * epsilon);
    expect_relative((family_mass / 4).convert_to<double>(), native[1], 512 * epsilon);
    for (std::size_t k = 2; k < prior.size(); ++k)
        EXPECT_EQ(proposal.receipt.moment_changes[k - 2], recovered_target[k] - prior[k]);

    const auto inverse = invert_eqmom_moments(schema, recovered);
    ASSERT_TRUE(inverse.valid());
    ASSERT_EQ(inverse.segments[0].status, Status::OneKernel);
    EXPECT_EQ(build_eqmom_quadrature(schema, recovered, inverse).segment(0).size(), 3u);
    const auto again = propose_eqmom_mass_preserving_beta1(schema, number, native, recovered, 0, reduction_band);
    EXPECT_EQ(again.receipt.reason, ReductionReason::AlreadyOneKernel);
    EXPECT_FALSE(again.candidate);
}

TEST(EqmomBetaReductionTest, ReconcilesNativeMassAndRejectsLostExactCountAcrossPacking)
{
    using enum EqmomCoordinateKind;
    const auto schema = conditioning_schema(Kernel::Beta, CubeRootPhysicalMass, 0, 2, centered_versions);
    const auto prior = rounded_mixture(reduction_mixture(), 1);
    const auto expanded = expanded_block(prior);
    const auto wrong_mass =
        propose_eqmom_mass_preserving_beta1(schema, 1, moles(prior[3] * (1 + 1e-8)), expanded, 0, reduction_band);
    EXPECT_EQ(wrong_mass.receipt.reason, ReductionReason::NativeMassMismatch);
    EXPECT_FALSE(wrong_mass.candidate);
    const auto shifted_count = propose_eqmom_mass_preserving_beta1(
        schema, std::nextafter(1., 2.), moles(prior[3]), expanded, 0, reduction_band);
    EXPECT_EQ(shifted_count.receipt.reason, ReductionReason::InvariantChanged);
    EXPECT_GT(shifted_count.receipt.relative_count_error, 0.);
    EXPECT_FALSE(shifted_count.candidate);
    EXPECT_EQ(expanded.moments, (std::vector<double>{prior.begin(), prior.end()}));
}

TEST(EqmomBetaReductionTest, DeclinesWhenTheReconciledFamilyCannotBuildSecondaryQuadrature)
{
    auto segment = beta(0, 1, 2, 3);
    segment.coordinate = EqmomCoordinateKind::CubeRootPhysicalMass;
    const auto schema = family({segment, tail(1, 1, 2)}, .125, Lower::OpenZero, centered_versions);
    const auto prior = rounded_mixture(reduction_mixture(), 1);
    auto expanded = expanded_block(prior);
    // The primary mean maps to the next kg above the tail cut. The lower
    // Laguerre point rounds onto the cut because its increment is below half an ULP.
    append(expanded, analytical_moments(Kernel::ShiftedGamma, {{.25, 0x1.8p-50}}, 0x1.8p-47, 3));
    const auto snapshot = expanded.moments;
    const double mass = Rational(Rational(prior[3]) + Rational(.25) + Rational(.125) * Rational(expanded.moments[6]))
                            .convert_to<double>();
    const auto inverse = invert_eqmom_moments(schema, expanded);
    ASSERT_TRUE(inverse.valid());
    EXPECT_THROW((void) build_eqmom_quadrature(schema, expanded, inverse), std::invalid_argument);
    const auto result = propose_eqmom_mass_preserving_beta1(schema, 1.25, moles(mass), expanded, 0, reduction_band);
    EXPECT_EQ(result.receipt.reason, ReductionReason::QuadratureFailure);
    EXPECT_FALSE(result.candidate);
    EXPECT_EQ(expanded.moments, snapshot);
}

TEST(EqmomBetaReductionTest, LargeOffsetsRetainTheMassRootEvenWhenNativePackingCannotResolveTheCubicOrder)
{
    using enum EqmomCoordinateKind;
    // The earlier 2^-14 minority now saturates the rarity ramp, so it
    // cannot supply a two-kernel reduction. Keep that decline and exercise
    // the same offset and packing gates above the ramp with 2^-9.
    const auto rare = rounded_mixture(reduction_mixture(.8, 0x1p-14, 0x1p-5), 1);
    const auto prior = rounded_mixture(reduction_mixture(.8, 0x1p-9, 0x1p-5), 1);
    const auto expanded = expanded_block(prior);
    const auto exact = exact_block(prior);
    for (const double alpha : {1., 2., 0x1p10, 0x1p20})
    {
        SCOPED_TRACE(alpha);
        const auto schema = conditioning_schema(Kernel::Beta, CubeRootPhysicalMass, alpha, 2, centered_versions);
        const auto rare_native =
            moles(oracle_mass(Kernel::Beta, CubeRootPhysicalMass, alpha, exact_block(rare)).convert_to<double>());
        const auto declined =
            propose_eqmom_mass_preserving_beta1(schema, 1, rare_native, expanded_block(rare), 0, {1, 1, 1});
        EXPECT_EQ(declined.receipt.predecessor_status, Status::ThreeKernels);
        EXPECT_EQ(declined.receipt.reason, ReductionReason::InvalidPredecessor);
        EXPECT_FALSE(declined.candidate);
        const auto native = moles(oracle_mass(Kernel::Beta, CubeRootPhysicalMass, alpha, exact).convert_to<double>());
        const auto proposed = propose_eqmom_mass_preserving_beta1(schema, 1, native, expanded, 0, {1, 1, 1});
        EXPECT_EQ(proposed.receipt.predecessor_status, Status::TwoKernels);
        EXPECT_GT(proposed.receipt.width, .001);
        const auto trial = exact_block(proposed.receipt.new_moments);
        const Rational mass_change = 3 * Rational(alpha) * (trial[2] - exact[2]) + trial[3] - exact[3];
        EXPECT_LE((boost::multiprecision::abs(mass_change) / (3 * Rational(alpha) * exact[2] + exact[3]))
                      .convert_to<double>(),
            512 * epsilon);
        if (alpha == 1.)
        {
            EXPECT_EQ(proposed.receipt.reason, ReductionReason::Accepted);
            EXPECT_TRUE(proposed.candidate);
        }
        else
        {
            EXPECT_EQ(proposed.receipt.reason, ReductionReason::PackingFailure);
            EXPECT_FALSE(proposed.candidate);
        }
    }
}

TEST(EqmomBetaReductionTest, OffsetSegmentConservesTheSignedQuadraticAndCubicMassChange)
{
    using enum EqmomCoordinateKind;
    auto segment = beta(1, 8, 2, 3);
    segment.coordinate = CubeRootPhysicalMass;
    const auto schema = family({segment, tail(8, 1, 2)}, 1., Lower::ClosedPhysicalMinimum, centered_versions);
    const auto target = rounded_mixture(reduction_mixture(), 1);
    auto prior = expanded_block(target);
    append(prior, analytical_moments(Kernel::ShiftedGamma, {{.25, 128.}}, 1., 3));
    const auto mass = oracle_mass(Kernel::Beta, CubeRootPhysicalMass, 1, exact_block(target));
    const auto native = moles(Rational(mass + 34).convert_to<double>());
    const auto packed = eqmom_pack_moments(schema, 1.25, native, prior);
    ASSERT_EQ(packed.omitted_mass_moment_segment, 1u);
    const auto canonical = eqmom_unpack_moments(schema, 1.25, native, packed);
    const auto result = propose_eqmom_mass_preserving_beta1(schema, 1.25, native, canonical, 0, reduction_band);
    ASSERT_EQ(result.receipt.reason, ReductionReason::Accepted);
    ASSERT_TRUE(result.candidate);
    EXPECT_EQ(result.candidate->compact.omitted_mass_moment_segment, 1u);
    EXPECT_TRUE(std::ranges::equal(canonical.segment(schema, 1), result.candidate->expanded.segment(schema, 1)));
    const auto old = exact_block(canonical.segment(schema, 0));
    const auto updated = exact_block(result.candidate->expanded.segment(schema, 0));
    EXPECT_EQ(updated[0], old[0]);
    EXPECT_EQ(updated[1], old[1]);
    const Rational quadratic_change = 3 * (updated[2] - old[2]), cubic_change = updated[3] - old[3];
    EXPECT_LT(quadratic_change * cubic_change, 0);
    EXPECT_LE(
        (boost::multiprecision::abs(quadratic_change + cubic_change) / (3 * old[2] + old[3])).convert_to<double>(),
        512 * epsilon);
}

TEST(EqmomBetaReductionTest, RejectsUnsupportedLayoutsVacancyAndInvalidPolicy)
{
    using enum EqmomCoordinateKind;
    const auto cubic = conditioning_schema(Kernel::Beta, CubeRootPhysicalMass, 0, 2, centered_versions);
    const auto affine = conditioning_schema(Kernel::Beta, PhysicalMass, 0, 2, centered_versions);
    const auto gamma = conditioning_schema(Kernel::ShiftedGamma, CubeRootPhysicalMass, 0, 2, centered_versions);
    const auto vacancy = expanded_block({});
    for (const auto [schema, reason] :
        {std::pair{&cubic, ReductionReason::Empty}, std::pair{&affine, ReductionReason::UnsupportedCoordinate},
            std::pair{&gamma, ReductionReason::UnsupportedKernel}})
    {
        const auto proposed = propose_eqmom_mass_preserving_beta1(*schema, 0, moles(0), vacancy, 0, reduction_band);
        EXPECT_EQ(proposed.receipt.reason, reason);
        EXPECT_FALSE(proposed.candidate);
    }
    const auto invalid = propose_eqmom_mass_preserving_beta1(cubic, 0, moles(0), vacancy, 0, {-1, 1, 1});
    EXPECT_EQ(invalid.receipt.reason, ReductionReason::InvalidInput);
    EXPECT_FALSE(invalid.candidate);
}

TEST(EqmomPackingTest, OneSegmentRetainsOnlyTheHigherOrders)
{
    for (unsigned n : {1u, 2u})
    {
        const auto schema = family({tail(8, n, n + 1)}, 2., Lower::ClosedPhysicalMinimum);
        const EqmomExpandedMoments expanded{analytical_moments(Kernel::ShiftedGamma, {{4., .75}}, .25, 2 * n + 1)};
        // Four bubbles with mean 8 + 2*(3/4) kg.
        const auto compact = eqmom_pack_moments(schema, 4., moles(38.), expanded);
        EXPECT_EQ(compact.omitted_count_segment, 0u);
        EXPECT_EQ(compact.omitted_mass_moment_segment, 0u);
        expect_block(compact.extra_scalars, std::span{expanded.moments}.subspan(2));
        const auto recovered = eqmom_unpack_moments(schema, 4., moles(38.), compact);
        expect_block(recovered.moments, expanded.moments);
        EXPECT_THROW((void) eqmom_pack_moments(schema, 4., moles(37.), expanded), std::invalid_argument);
    }
}

TEST(EqmomPackingTest, BinaryScalingPreservesStocksOutsideTheIntermediatePhysicalProductRange)
{
    for (const int exponent : {-600, 600})
    {
        const double scale = std::scalbn(1., exponent);
        const double number = std::scalbn(1., exponent < 0 ? -500 : 500);
        const auto catalog = std::make_shared<const SpeciesCatalog>(
            std::vector<SpeciesDefinition>{{7, "A", scale, {{"X", 1}}, {SpeciesPhase::Dispersed}}});
        const EqmomPopulationSchema schema{
            catalog, catalog->fingerprint(), "bubbles", PhaseBinding{}, scale, {{7, 1.}}, {tail(0, 1, 2)}};
        const std::array stock{number};
        expect_relative(schema.scaled_mass(stock), number);
        expect_block(schema.species_moles(number), stock);
        const auto compact = eqmom_initialize_monodisperse(schema, number, stock);
        const auto recovered = eqmom_unpack_moments(schema, number, stock, compact);
        const std::array expected{number, number, number};
        expect_block(recovered.moments, expected);
    }
}

TEST(EqmomPackingTest, RecoveredMeanCannotRoundAcrossTheExcludedUpperBoundary)
{
    const auto schema = family({beta(0, 1, 1, 2)});
    const EqmomExpandedMoments interior{analytical_moments(Kernel::Beta, {{1., 1. - 0x1p-48}}, 0., 3)};
    ASSERT_EQ(invert_eqmom_moments(schema, interior).segments.front().status, Status::Dirac);
    EXPECT_THROW((void) eqmom_pack_moments(schema, 1., moles(1.), interior), std::invalid_argument);
}

TEST(EqmomPackingTest, HeterogeneousSegmentTiesAndDifferentTagsUseRetainedLayoutInOrdinalOrder)
{
    const auto schema = family({beta(0, 2, 1, 2), beta(2, 6, 2, 4), tail(6, 1, 3)}, 2.);
    for (bool tied : {true, false})
    {
        // n=(2,2,1), d=(1,2,1). With J1=(1,.5,.25), the count and t maxima tie at segments 0 and 1.
        // Increasing the second local mean makes only the omitted shifted first moment move to segment 1.
        const double middle_first = tied ? .5 : 1.;
        EqmomExpandedMoments expanded;
        append(expanded, analytical_moments(Kernel::Beta, {{2., .5}}, 0., 3));
        append(expanded, analytical_moments(Kernel::Beta, {{2., middle_first / 2}}, 0.));
        append(expanded, analytical_moments(Kernel::ShiftedGamma, {{1., .25}}, 0., 3));
        const double mass = 2. + 4. + 4. * middle_first + 6.5;
        const auto compact = eqmom_pack_moments(schema, 5., moles(mass), expanded);
        EXPECT_EQ(compact.omitted_count_segment, 0u);
        EXPECT_EQ(compact.omitted_mass_moment_segment, tied ? 0u : 1u);
        const std::array expected_scalars{expanded.moments[2], expanded.moments[5], expanded.moments[6],
            expanded.moments[7], expanded.moments[10], 2., 1., tied ? .5 : 1., .25};
        expect_block(compact.extra_scalars, expected_scalars);
        expect_block(eqmom_unpack_moments(schema, 5., moles(mass), compact).moments, expanded.moments);
        auto corrupt = compact;
        corrupt.omitted_count_segment = 3;
        EXPECT_THROW((void) eqmom_unpack_moments(schema, 5., moles(mass), corrupt), std::invalid_argument);
        corrupt = compact;
        corrupt.extra_scalars.pop_back();
        EXPECT_THROW((void) eqmom_unpack_moments(schema, 5., moles(mass), corrupt), std::invalid_argument);
    }
}

TEST(EqmomPackingTest, PositiveOffsetWithoutNativeResolutionFailsEvenWhenNominalResidualMatches)
{
    constexpr double base = 0x1p40, rare = 0x1p-54;
    const auto schema =
        family({beta(base, base + 1, 1, 2), beta(base + 1, base + 3, 1, 2)}, 3., Lower::ClosedPhysicalMinimum);
    EqmomExpandedMoments expanded;
    append(expanded, analytical_moments(Kernel::Beta, {{rare, .5}}, 0., 3));
    append(expanded, analytical_moments(Kernel::Beta, {{1., .5}}, 0., 3));
    // A nominally accurate cancellation cannot prove an omitted low-order
    // moment whose propagated native-stock error exceeds its relative budget.
    EXPECT_THROW((void) eqmom_pack_moments(schema, 1., moles(base + 2), expanded), std::invalid_argument);
}

TEST(EqmomPackingTest, NativeMassCannotResolveRarePositiveOffsetEvenWhenThePhysicalAtomIsRepresentable)
{
    constexpr double base = 0x1p40, rare = 0x1p-10, distance = 0x1p-12;
    const auto schema =
        family({beta(base, base + 1, 1, 2), beta(base + 1, base + 2, 1, 2)}, 1., Lower::ClosedPhysicalMinimum);
    EqmomExpandedMoments expanded;
    append(expanded, analytical_moments(Kernel::Beta, {{1., 0.}}, 0., 3));
    append(expanded, analytical_moments(Kernel::Beta, {{rare, distance}}, 0., 3));
    const double minority_mass = (base + 1) + distance;
    ASSERT_GT(minority_mass, base + 1);
    const double native_mass = std::fma(rare, minority_mass, base);
    // A binary64 mass stock at this magnitude rounds away the whole rare*distance contribution.
    EXPECT_THROW((void) eqmom_pack_moments(schema, 1. + rare, moles(native_mass), expanded), std::invalid_argument);
}

TEST(EqmomMigrationTest, MonodisperseInitializationLocatesMassAndRespectsEndpointOwnership)
{
    const auto schema = family({beta(1, 3, 1, 2), beta(3, 7, 2, 3)}, 2., Lower::ClosedPhysicalMinimum);
    for (const double mass : {1., 2., 3., 4.})
    {
        SCOPED_TRACE(mass);
        const auto compact = eqmom_initialize_monodisperse(schema, 3., moles(3. * mass));
        const auto expanded = eqmom_unpack_moments(schema, 3., moles(3. * mass), compact);
        const bool first = mass < 3.;
        const double local = first ? (mass - 1.) / 2. : (mass - 3.) / 4.;
        expect_block(expanded.segment(schema, 0), analytical_moments(Kernel::Beta, {{first ? 3. : 0., local}}, 0., 3));
        expect_block(expanded.segment(schema, 1), analytical_moments(Kernel::Beta, {{first ? 0. : 3., local}}, 0., 5));
    }
    for (double mass : {.5, 7., 8.})
        EXPECT_THROW((void) eqmom_initialize_monodisperse(schema, 3., moles(3. * mass)), std::invalid_argument);
    auto vacuum = eqmom_initialize_monodisperse(schema, 0., moles(0.));
    const auto empty = eqmom_unpack_moments(schema, 0., moles(0.), vacuum);
    EXPECT_EQ(invert_eqmom_moments(schema, empty).segments.at(0).status, Status::Empty);
}

TEST(EqmomMigrationTest, ExactLegacyPivotsPreserveAllLocalOrdersAndEnforceAtomCapacity)
{
    const auto schema = family({beta(0, 2, 1, 2), beta(2, 6, 2, 3)}, .5);
    // The legacy coordinate is mass/x*. The second pivot belongs to the right segment at local y=0.
    const std::array split{QbmmAtom{2., 2.}, QbmmAtom{3., 4.}};
    const auto migrated = eqmom_migrate_mass_pivots(schema, 5., moles(8.), split);
    const auto expanded = eqmom_unpack_moments(schema, 5., moles(8.), migrated);
    expect_block(expanded.segment(schema, 0), analytical_moments(Kernel::Beta, {{2., .5}}, 0., 3));
    expect_block(expanded.segment(schema, 1), analytical_moments(Kernel::Beta, {{3., 0.}}, 0.));
    const std::array pair{QbmmAtom{2., 4.}, QbmmAtom{3., 10.}};
    const auto atomic_pair = eqmom_migrate_mass_pivots(schema, 5., moles(19.), pair);
    const auto expanded_pair = eqmom_unpack_moments(schema, 5., moles(19.), atomic_pair);
    expect_block(expanded_pair.segment(schema, 1), analytical_moments(Kernel::Beta, {{2., 0.}, {3., .75}}, 0.));
    EXPECT_EQ(invert_eqmom_moments(schema, expanded_pair).segments.at(1).status, Status::AtomicPair);
    const std::array unsupported{QbmmAtom{2., 1.}, QbmmAtom{3., 3.}};
    EXPECT_THROW((void) eqmom_migrate_mass_pivots(schema, 5., moles(5.5), unsupported), std::invalid_argument);
    for (double pivot : {0., 12., 14.})
        EXPECT_THROW((void) eqmom_migrate_mass_pivots(schema, 1., moles(.5 * pivot), std::array{QbmmAtom{1., pivot}}),
            std::invalid_argument);
    EXPECT_THROW((void) eqmom_migrate_mass_pivots(schema, 5., moles(7.), split), std::invalid_argument);
}

TEST(EqmomMigrationTest, PreservesAResolvableNearLowerPivotInATwoAtomSegment)
{
    const auto schema = family({tail(1, 2, 3)}, 1., Lower::ClosedPhysicalMinimum);
    constexpr double local = 0x1p-48;
    const std::array pivots{QbmmAtom{1., 1. + local}, QbmmAtom{1., 2.}};
    const auto stock = moles(3. + local);
    const auto packed = eqmom_migrate_mass_pivots(schema, 2., stock, pivots);
    const auto expanded = eqmom_unpack_moments(schema, 2., stock, packed);
    const auto inversion = invert_eqmom_moments(schema, expanded);
    ASSERT_EQ(inversion.segments.front().status, Status::AtomicPair);
    EXPECT_GT(inversion.segments.front().components[0].physical_mean_kg, 1.);
    expect_relative(inversion.segments.front().components[0].local_mean, local);
}

TEST(EqmomMigrationTest, RoundedLegacyMassCannotChangeTheSideOfAnInternalBoundary)
{
    constexpr double scale = 1. + 0x1p-27, pivot = 1. - 0x1p-27;
    const auto schema = family({beta(0, 1, 1, 2), tail(1, 1, 2)}, scale);
    // (1-d)*(1+d)=1-d^2 lies in the first bin, but the rounded product is the right-owned boundary.
    EXPECT_LT(std::fma(pivot, scale, -1.), 0.);
    EXPECT_EQ(schema.owning_segment(pivot * scale), 1u);
    EXPECT_THROW((void) eqmom_migrate_mass_pivots(schema, 1., moles(1.), std::array{QbmmAtom{1., pivot}}),
        std::invalid_argument);
}

double legendre(unsigned degree, double z)
{
    const double z2 = z * z;
    if (degree == 3)
        return .5 * z * std::fma(5., z2, -3.);
    return .125 * z * std::fma(z2, std::fma(63., z2, -70.), 15.);
}

TEST(EqmomInversionTest, PositiveDensitiesCanHaveIdenticalStoredOrdersAndDistinctRightBoundaryTraces)
{
    // The independent five-point Gauss-Legendre rule integrates the products y^k P_j(2y-1)
    // exactly through k+j=9, the largest degree in this test.
    const double outer = std::sqrt(5. + 2. * std::sqrt(10. / 7.)) / 3.;
    const double inner = std::sqrt(5. - 2. * std::sqrt(10. / 7.)) / 3.;
    const double w_outer = (322. - 13. * std::sqrt(70.)) / 900.;
    const double w_inner = (322. + 13. * std::sqrt(70.)) / 900.;
    const std::array abscissas{-outer, -inner, 0., inner, outer};
    const std::array weights{w_outer, w_inner, 128. / 225., w_inner, w_outer};
    for (const unsigned n : {1u, 2u})
    {
        const unsigned degree = 2 * n + 1;
        const auto schema = family({beta(0, 1, n, n + 1)});
        const auto density = [degree](double sign, double z) { return std::fma(sign * .5, legendre(degree, z), 1.); };
        // |P_j(z)| <= 1 on [-1,1]; both densities are bounded below by 1/2.
        expect_relative(density(1., 1.), 1.5);
        expect_relative(density(-1., 1.), .5);
        for (const double sign : {-1., 1.})
        {
            std::vector<Sum> integrals(degree);
            for (std::size_t i = 0; i < weights.size(); ++i)
            {
                const double y = .5 * (1. + abscissas[i]);
                double term = .5 * weights[i] * density(sign, abscissas[i]);
                for (auto& sum : integrals)
                {
                    sum += term;
                    term *= y;
                }
            }
            std::vector<double> moments;
            for (unsigned k = 0; k < degree; ++k)
            {
                moments.push_back(integrals[k].value());
                expect_relative(moments.back(), 1. / (k + 1));
            }
            const auto result = invert_eqmom_segment(schema, 0, moments);
            ASSERT_EQ(result.status, Status::OneKernel);
            expect_relative(result.components[0].local_mean, .5);
            expect_relative(result.components[0].width, .5);
        }
    }
}
using CoordinateKind = EqmomCoordinateKind;
constexpr auto physical_mass = CoordinateKind::PhysicalMass;
constexpr auto cube_root_mass = CoordinateKind::CubeRootPhysicalMass;

double cubic_mean(Kernel kind, double origin, double scale, double mean, double width)
{
    // Closed Beta and Gamma raw-moment integrals, evaluated independently
    // of the scaled coefficient and conditional recurrence implementations.
    double second = mean * (mean + width);
    double third = second * (mean + 2 * width);
    if (kind == Kernel::Beta)
    {
        second /= 1 + width;
        third /= (1 + width) * (1 + 2 * width);
    }
    return origin * origin * origin + 3 * origin * origin * scale * mean + 3 * origin * scale * scale * second +
           scale * scale * scale * third;
}

struct KernelErrors
{
    double packing = 0, primary_moments = 0, secondary_moments = 0, primary_kg = 0, secondary_kg = 0;

    void report() const
    {
        const auto write = [](const char* name, double error)
        {
            std::ostringstream value;
            value << std::scientific << error;
            ::testing::Test::RecordProperty(name, value.str());
        };
        write("max_pack_error", packing);
        write("max_primary_moment_error", primary_moments);
        write("max_secondary_moment_error", secondary_moments);
        write("max_primary_kg_error", primary_kg);
        write("max_secondary_kg_error", secondary_kg);
    }
};

void check_kernel(const EqmomPopulationSchema& kernel, const EqmomExpandedMoments& reference,
    const EqmomExpandedMoments& recovered, const EqmomFamilyInversion& inversion, const EqmomQuadratureRule& rule,
    std::span<const double> kg, KernelErrors& errors)
{
    const auto& schema = kernel;
    expect_block(recovered.moments, reference.moments);
    for (std::size_t k = 0; k < reference.moments.size(); ++k)
        if (reference.moments[k] > 0)
            errors.packing =
                std::max(errors.packing, std::abs(recovered.moments[k] - reference.moments[k]) / reference.moments[k]);
    for (std::size_t r = 0; r < kg.size(); ++r)
    {
        SCOPED_TRACE(r);
        const auto& segment = inversion.segments[r];
        ASSERT_TRUE(segment.valid()) << static_cast<int>(segment.status);
        for (double error : segment.relative_moment_errors)
            errors.primary_moments = std::max(errors.primary_moments, error);
        for (double error : rule.relative_moment_errors[r])
            errors.secondary_moments = std::max(errors.secondary_moments, error);
        Sum primary, secondary;
        for (const auto& component : std::span{segment.components}.first(segment.active_components))
            primary += component.weight * component.physical_mean_kg;
        for (const auto& node : rule.segment(r))
        {
            EXPECT_GT(node.weight, 0.);
            EXPECT_EQ(schema.owning_segment(node.physical_mass_kg), r);
            secondary += node.weight * node.physical_mass_kg;
        }
        expect_relative(primary.value(), kg[r], (256 + 512) * epsilon);
        expect_relative(secondary.value(), kg[r], (256 + 4096) * epsilon);
        if (kg[r] > 0)
        {
            errors.primary_kg = std::max(errors.primary_kg, std::abs(primary.value() - kg[r]) / kg[r]);
            errors.secondary_kg = std::max(errors.secondary_kg, std::abs(secondary.value() - kg[r]) / kg[r]);
        }
    }
}

TEST(EqmomCubeRootKernelTest, SingleSegmentAtomsSpanEightDecadesAtIndependentStockScales)
{
    KernelErrors errors;
    constexpr std::array kinds{cube_root_mass};
    for (const auto kind : {Kernel::Beta, Kernel::ShiftedGamma})
        for (const auto [kg_power, count_power] : {std::pair{-600, 400}, std::pair{0, 0}, std::pair{600, -400}})
            for (const double low_count : {1., 7.})
            {
                SCOPED_TRACE(::testing::Message() << static_cast<int>(kind) << ' ' << kg_power << ' ' << low_count);
                const double kg = std::scalbn(1., kg_power), count = std::scalbn(1., count_power);
                const double low = kg, high = 1e8 * kg;
                const double lower = kg / 8, upper = 1.25e8 * kg;
                const double mass_scale = std::scalbn(kg, 27);
                const auto schema = family({kind == Kernel::Beta ? beta(lower, upper, 2, 3) : tail(lower, 2, 3)},
                    mass_scale, Lower::ClosedPhysicalMinimum);
                const auto kernel = eqmom_test::with_coordinates(schema, kinds);
                const double b = std::cbrt(lower);
                const double a = kind == Kernel::Beta ? std::cbrt(upper) - b : std::cbrt(mass_scale);
                const double x_lo = (std::cbrt(low) - b) / a, x_hi = (std::cbrt(high) - b) / a;
                const double total_count = (low_count + 1) * count;
                const double total_mass = (low_count * count) * low + count * high;
                const auto stock = moles(total_mass);
                const EqmomExpandedMoments input{
                    analytical_moments(kind, {{low_count * count, x_lo}, {count, x_hi}}, 0.)};
                const auto packed = eqmom_pack_moments(kernel, total_count, stock, input);
                EXPECT_EQ(packed.extra_scalars.size(), 3u);
                const auto recovered = eqmom_unpack_moments(kernel, total_count, stock, packed);
                const auto inversion = invert_eqmom_moments(kernel, recovered);
                const auto& segment = inversion.segments.front();
                ASSERT_EQ(segment.status, Status::AtomicPair);
                ASSERT_EQ(segment.active_components, 2u);
                // Recovering a small atom by the two-point determinant has
                // an error scale set by the ratio of the local means.
                const double atom_tolerance = 2048 * epsilon * x_hi / x_lo;
                expect_relative(segment.components[0].weight, low_count * count, atom_tolerance);
                expect_relative(segment.components[1].weight, count, atom_tolerance);
                expect_relative(segment.components[0].physical_mean_kg, low, atom_tolerance);
                expect_relative(segment.components[1].physical_mean_kg, high, atom_tolerance);
                expect_block(schema.species_moles(schema.scaled_mass(stock)), stock);
                const auto rule = build_eqmom_quadrature(kernel, recovered, inversion);
                check_kernel(kernel, input, recovered, inversion, rule, std::array{total_mass}, errors);
            }
    errors.report();
}

TEST(EqmomCubeRootKernelTest, PositiveWidthMixturesCertifyFiveMomentsAndTrueMassAcrossEightDecades)
{
    KernelErrors errors;
    constexpr std::array kinds{cube_root_mass};
    for (const auto kind : {Kernel::Beta, Kernel::ShiftedGamma})
        for (const auto [kg_power, count_power] : {std::pair{-600, 400}, std::pair{0, 0}, std::pair{600, -400}})
            for (const unsigned q : {3u, 7u})
            {
                SCOPED_TRACE(::testing::Message() << static_cast<int>(kind) << ' ' << kg_power << ' ' << q);
                const double kg = std::scalbn(1., kg_power), count = std::scalbn(1., count_power);
                const double mass_scale = std::scalbn(kg, 27);
                const double lower = kg, upper = 1e8 * kg;
                const bool bounded = kind == Kernel::Beta;
                const auto schema = family(
                    {bounded ? beta(lower, upper, 2, q) : tail(lower, 2, q)}, mass_scale, Lower::ClosedPhysicalMinimum);
                const auto kernel = eqmom_test::with_coordinates(schema, kinds);
                const double b = std::cbrt(lower);
                const double a = bounded ? std::cbrt(upper) - b : std::cbrt(mass_scale);
                const double lo = bounded ? .25 : .5, hi = bounded ? .75 : 2.;
                constexpr double width = .125;
                const double left = .375 * count, right = .625 * count;
                const double mean_left = cubic_mean(kind, b, a, lo, width);
                const double mean_right = cubic_mean(kind, b, a, hi, width);
                const double mass = left * mean_left + right * mean_right;
                const auto stock = moles(mass);
                const EqmomExpandedMoments input{analytical_moments(kind, {{left, lo}, {right, hi}}, width)};
                const auto packed = eqmom_pack_moments(kernel, count, stock, input);
                const auto recovered = eqmom_unpack_moments(kernel, count, stock, packed);
                const auto inversion = invert_eqmom_moments(kernel, recovered);
                const auto& fit = inversion.segments.front();
                ASSERT_EQ(fit.status, Status::TwoKernels);
                ASSERT_EQ(fit.active_components, 2u);
                const double parameter_tolerance = 1024 * epsilon * std::pow(hi / (hi - lo), 4);
                expect_relative(fit.components[0].weight, left, parameter_tolerance);
                expect_relative(fit.components[1].weight, right, parameter_tolerance);
                expect_relative(fit.components[0].physical_mean_kg, mean_left, parameter_tolerance);
                expect_relative(fit.components[1].physical_mean_kg, mean_right, parameter_tolerance);
                expect_block(schema.species_moles(schema.scaled_mass(stock)), stock);
                const auto rule = build_eqmom_quadrature(kernel, recovered, inversion);
                EXPECT_EQ(rule.points.size(), 2u * q);
                check_kernel(kernel, input, recovered, inversion, rule, std::array{mass}, errors);
            }
    errors.report();
}

TEST(EqmomCubeRootKernelTest, BothKernelsCertifyEveryRankAndContinuousMeanIsAnExpectation)
{
    constexpr std::array kinds{cube_root_mass};
    for (const auto kind : {Kernel::Beta, Kernel::ShiftedGamma})
    {
        SCOPED_TRACE(static_cast<int>(kind));
        const bool bounded = kind == Kernel::Beta;
        const auto schema =
            family({bounded ? beta(1., 27., 2, 3) : tail(1., 2, 3)}, bounded ? 8. : 1., Lower::ClosedPhysicalMinimum);
        const auto kernel = eqmom_test::with_coordinates(schema, kinds);
        const double mean = bounded ? .5 : 1.;
        std::vector<std::pair<Status, std::vector<double>>> cases{{Status::Empty, analytical_moments(kind, {}, 0.)},
            {Status::EndpointDirac, analytical_moments(kind, {{2., 0.}}, 0.)},
            {Status::Dirac, analytical_moments(kind, {{2., .25}}, 0.)},
            {Status::AtomicPair, analytical_moments(kind, {{2., 0.}, {1., .75}}, 0.)},
            {Status::OneKernel, analytical_moments(kind, {{1., mean}}, mean)},
            {Status::TwoKernels, analytical_moments(kind, {{.375, .25}, {.625, .75}}, .125)}};
        if (!bounded)
            cases.back().second = analytical_moments(kind, {{.375, .5}, {.625, 2.}}, .125);
        for (const auto& [status, moments] : cases)
        {
            SCOPED_TRACE(static_cast<int>(status));
            const EqmomExpandedMoments expanded{moments};
            const auto result = invert_eqmom_moments(kernel, expanded);
            const auto& fit = result.segments.front();
            ASSERT_EQ(fit.status, status);
            const auto rule = build_eqmom_quadrature(kernel, expanded, result);
            if (status == Status::OneKernel)
            {
                // Uniform Beta or unit exponential Gamma, respectively.
                const double expected_kg = bounded ? 10. : 16.;
                expect_relative(fit.components.front().physical_mean_kg, expected_kg, 512 * epsilon);
                ASSERT_EQ(rule.points.size(), 3u);
                Sum mass;
                for (const auto& node : rule.points)
                    mass += node.weight * node.physical_mass_kg;
                expect_relative(mass.value(), expected_kg, 4096 * epsilon);
            }
        }
    }
}

TEST(EqmomCubeRootKernelTest, ScalesWideLocalPowersAndOverrangeExtensiveKg)
{
    constexpr std::array kinds{cube_root_mass};
    const auto schema = family({tail(0., 2, 3)}, 0x1p-900);
    const auto kernel = eqmom_test::with_coordinates(schema, kinds);
    constexpr double count = 0x1p-600, local = 0x1p350, atom_kg = 0x1p150;
    const EqmomExpandedMoments expanded{analytical_moments(Kernel::ShiftedGamma, {{count, local}}, 0.)};
    const auto stock = moles(count * atom_kg);
    const auto recovered =
        eqmom_unpack_moments(kernel, count, stock, eqmom_pack_moments(kernel, count, stock, expanded));
    expect_block(recovered.moments, expanded.moments);
    const auto inversion = invert_eqmom_moments(kernel, recovered);
    ASSERT_EQ(inversion.segments.front().status, Status::Dirac);
    const auto rule = build_eqmom_quadrature(kernel, recovered, inversion);
    ASSERT_EQ(rule.points.size(), 1u);
    expect_relative(rule.points.front().physical_mass_kg, atom_kg);

    const auto catalog = std::make_shared<const SpeciesCatalog>(
        std::vector<SpeciesDefinition>{{7, "A", 0x1p650, {{"X", 1}}, {SpeciesPhase::Dispersed}}});
    const EqmomPopulationSchema large{
        catalog, catalog->fingerprint(), "bubbles", PhaseBinding{}, 0x1p650, {{7, 1.}}, {tail(0., 2, 3)}};
    const auto overrange = eqmom_test::with_coordinates(large, kinds);
    const std::array native{0x1p500};
    const EqmomExpandedMoments large_input{std::vector<double>(5, native[0])};
    const auto restored = eqmom_unpack_moments(
        overrange, native[0], native, eqmom_pack_moments(overrange, native[0], native, large_input));
    expect_block(restored.moments, large_input.moments);
    const auto large_inversion = invert_eqmom_moments(overrange, restored);
    ASSERT_EQ(large_inversion.segments.front().status, Status::Dirac);
    const auto large_rule = build_eqmom_quadrature(overrange, restored, large_inversion);
    ASSERT_EQ(large_rule.points.size(), 1u);
    expect_relative(large_rule.points.front().physical_mass_kg, 0x1p650);
}

TEST(EqmomMixedKernelTest, RawLayoutDifferentPivotsAndPhysicalAdmissionAcrossAllSegments)
{
    const auto schema = family(
        {beta(.125, 1., 1, 2), beta(1., 1e8, 2, 3), beta(1e8, 1.125e8, 1, 2)}, 0x1p27, Lower::ClosedPhysicalMinimum);
    constexpr std::array kinds{physical_mass, cube_root_mass, physical_mass};
    const auto kernel = eqmom_test::with_coordinates(schema, kinds);
    const double b = 1., a = std::cbrt(1e8) - b;
    EqmomExpandedMoments input;
    append(input, analytical_moments(Kernel::Beta, {{11., .5}}, 0., 3));
    append(input, analytical_moments(Kernel::Beta, {{.375, .25}, {.625, .75}}, .125));
    append(input, analytical_moments(Kernel::Beta, {{.03125, .5}}, 0., 3));
    const std::array kg{11. * .5625,
        .375 * cubic_mean(Kernel::Beta, b, a, .25, .125) + .625 * cubic_mean(Kernel::Beta, b, a, .75, .125),
        .03125 * 1.0625e8};
    const auto native = moles(kg[0] + kg[1] + kg[2]);
    const double number = 12.03125;
    const auto packed = eqmom_pack_moments(kernel, number, native, input);
    const auto left = input.segment(schema, 0), middle = input.segment(schema, 1), right = input.segment(schema, 2);
    const std::array expected_compact{
        left[2], middle[1], middle[2], middle[4], right[2], middle[0], right[0], left[1], right[1]};
    EXPECT_EQ(packed.omitted_count_segment, 0u);
    EXPECT_EQ(packed.omitted_mass_moment_segment, 1u);
    EXPECT_EQ(packed.extra_scalars.size(), schema.total_moment_width() - 2);
    expect_block(packed.extra_scalars, expected_compact);
    const auto recovered = eqmom_unpack_moments(kernel, number, native, packed);
    const auto inversion = invert_eqmom_moments(kernel, recovered);
    ASSERT_TRUE(inversion.valid());
    EXPECT_EQ(inversion.segments[1].status, Status::TwoKernels);
    KernelErrors errors;
    check_kernel(kernel, input, recovered, inversion, build_eqmom_quadrature(kernel, recovered, inversion), kg, errors);
    errors.report();

    for (const double kg_per_atom : {.5, 8e6, 1e8})
    {
        SCOPED_TRACE(kg_per_atom);
        const auto stock = moles(2 * kg_per_atom);
        const auto shape = eqmom_initialize_monodisperse(kernel, 2., stock);
        const auto restored = eqmom_unpack_moments(kernel, 2., stock, shape);
        const auto fit = invert_eqmom_moments(kernel, restored);
        ASSERT_TRUE(fit.valid());
        const auto rule = build_eqmom_quadrature(kernel, restored, fit);
        ASSERT_EQ(rule.points.size(), 1u);
        EXPECT_EQ(rule.points[0].segment_index, schema.owning_segment(kg_per_atom));
        expect_relative(rule.points[0].physical_mass_kg, kg_per_atom);
        expect_relative(rule.points[0].weight, 2.);
    }

    constexpr std::array weights{4., 1., 2., .03125};
    constexpr std::array masses{.5, 1e6, 8e6, 1.01e8};
    std::vector<QbmmAtom> pivots;
    double migrated_mass = 0, migrated_count = 0;
    for (std::size_t i = 0; i < masses.size(); ++i)
    {
        pivots.push_back({weights[i], masses[i] / schema.mass_scale_kg()});
        migrated_mass += weights[i] * masses[i];
        migrated_count += weights[i];
    }
    const auto migrated = eqmom_migrate_mass_pivots(kernel, migrated_count, moles(migrated_mass), pivots);
    const auto restored = eqmom_unpack_moments(kernel, migrated_count, moles(migrated_mass), migrated);
    const auto fit = invert_eqmom_moments(kernel, restored);
    ASSERT_TRUE(fit.valid());
    const auto rule = build_eqmom_quadrature(kernel, restored, fit);
    ASSERT_EQ(rule.points.size(), masses.size());
    for (std::size_t i = 0; i < masses.size(); ++i)
    {
        EXPECT_EQ(rule.points[i].segment_index, schema.owning_segment(masses[i]));
        expect_relative(rule.points[i].physical_mass_kg, masses[i], 512 * epsilon);
        expect_relative(rule.points[i].weight, weights[i], 512 * epsilon);
    }
}

TEST(EqmomMixedKernelTest, LeadingMassPivotUsesPhysicalContributionAndOrdinalTies)
{
    const auto schema = family({beta(0., 1., 2, 3), beta(1., 2., 1, 2)}, 2.);
    constexpr std::array kinds{cube_root_mass, physical_mass};
    const auto kernel = eqmom_test::with_coordinates(schema, kinds);
    for (const double right_mean : {.125, .25})
    {
        EqmomExpandedMoments input;
        append(input, analytical_moments(Kernel::Beta, {{1., .5}}, 0.));
        append(input, analytical_moments(Kernel::Beta, {{1., right_mean}}, 0., 3));
        // Both leading coefficients are 1 kg. M3 of the left bin is .125,
        // so equal count and mass contributions use the lower ordinal.
        const auto packed = eqmom_pack_moments(kernel, 2., moles(.125 + 1. + right_mean), input);
        EXPECT_EQ(packed.omitted_count_segment, 0u);
        EXPECT_EQ(packed.omitted_mass_moment_segment, right_mean == .125 ? 0u : 1u);
        expect_block(packed.extra_scalars, std::array{.5, .25, .0625, right_mean * right_mean, 1., .125});
    }
}

TEST(EqmomCubeRootKernelTest, RejectsUnsupportedLayoutAndInvalidOrUnresolvedWidths)
{
    constexpr std::array kinds{cube_root_mass};
    const auto one_node = family({beta(0., 1., 1, 2)});
    EXPECT_THROW((eqmom_test::with_coordinates(one_node, kinds)), std::invalid_argument);
    EXPECT_THROW(family({beta(0., 1., 2, 2)}), std::invalid_argument);
    const auto no_interior = family({beta(1., std::nextafter(1., infinity), 2, 3)}, 1., Lower::ClosedPhysicalMinimum);
    EXPECT_THROW((eqmom_test::with_coordinates(no_interior, kinds)), std::invalid_argument);

    const auto gamma = family({tail(0., 2, 3)});
    const auto stieltjes = eqmom_test::with_coordinates(gamma, kinds);
    const std::array range_defect{1., 1., 2., 4., 9.};
    EXPECT_EQ(invert_eqmom_segment(stieltjes, 0, range_defect).status, Status::InconsistentRank);

    const auto beta_schema = family({beta(0., 1., 2, 3)});
    const auto bounded = eqmom_test::with_coordinates(beta_schema, kinds);
    const auto ambiguous = analytical_moments(Kernel::Beta, {{.5, .03125}, {.5, .25}}, 1.);
    EXPECT_EQ(invert_eqmom_segment(bounded, 0, ambiguous).status, Status::AmbiguousWidth);
    auto tangent = ambiguous;
    // Independently solve dM4(sigma)/d sigma = 0 holding M0..M3
    // fixed, with M4 obtained from the rank-two determinant equation.
    // The tangent is at sigma ≈ .81662613198 before rounding M4.
    tangent[4] = 0x1.a7e6a7b01772fp-5;
    EXPECT_EQ(invert_eqmom_segment(bounded, 0, tangent).status, Status::IllConditioned);
    const auto centered = eqmom_test::with_coordinates(bounded, kinds, centered_versions);
    EXPECT_EQ(invert_eqmom_segment(centered, 0, tangent).status, Status::IllConditioned);
    const auto nearly_merged = analytical_moments(Kernel::Beta, {{.5, .5 - 0x1p-25}, {.5, .5 + 0x1p-25}}, 0.);
    // All orders are close to a Dirac, but the variance exceeds the perturbed-atom rounding allowance.
    EXPECT_EQ(invert_eqmom_segment(bounded, 0, nearly_merged).status, Status::IllConditioned);
    EXPECT_EQ(invert_eqmom_segment(centered, 0, nearly_merged).status, Status::IllConditioned);
}

TEST(EqmomCubeRootKernelTest, RejectsPhysicalCollapseAndPreservesCutOwnership)
{
    const auto schema = family({beta(1., 27., 2, 3), tail(27., 2, 3)}, 8., Lower::ClosedPhysicalMinimum);
    constexpr std::array kinds{cube_root_mass, cube_root_mass};
    const auto kernel = eqmom_test::with_coordinates(schema, kinds);
    const auto left = eqmom_coordinate_detail::EqmomSegmentCoordinate{kernel, 0},
               right = eqmom_coordinate_detail::EqmomSegmentCoordinate{kernel, 1};
    EXPECT_EQ(left.local_to_physical_mass_kg(0.), 1.);
    EXPECT_EQ(left.local_to_physical_mass_kg(1.), 27.);
    EXPECT_EQ(right.local_to_physical_mass_kg(0.), 27.);
    EXPECT_EQ(left.physical_mass_kg_to_local(27.), 1.);
    EXPECT_EQ(right.physical_mass_kg_to_local(27.), 0.);
    const double below = std::nextafter(27., 1.), above = std::nextafter(27., infinity);
    const double x = left.physical_mass_kg_to_local(below), y = right.physical_mass_kg_to_local(above);
    EXPECT_LT(x, 1.);
    EXPECT_GT(y, 0.);
    EXPECT_EQ(schema.owning_segment(left.local_to_physical_mass_kg(x)), 0u);
    EXPECT_EQ(schema.owning_segment(right.local_to_physical_mass_kg(y)), 1u);
    expect_relative(left.local_to_physical_mass_kg(x), below);
    expect_relative(right.local_to_physical_mass_kg(y), above);

    const auto tight = family({beta(1., 1. + 0x1p-40, 2, 3)}, 1., Lower::ClosedPhysicalMinimum);
    constexpr std::array tight_kinds{cube_root_mass};
    const auto narrow = eqmom_test::with_coordinates(tight, tight_kinds);
    EXPECT_FALSE(
        std::isfinite(eqmom_coordinate_detail::EqmomSegmentCoordinate{narrow, 0}.local_to_physical_mass_kg(0x1p-20)));
    const double next = .5 + 0x1p-25;
    const EqmomExpandedMoments expanded{analytical_moments(Kernel::Beta, {{1., .5}, {1., next}}, 0.)};
    const EqmomFamilyInversion unresolved{{EqmomSegmentInversion{
        Status::AtomicPair, {EqmomPrimaryComponent{1., .5, 1., 0.}, EqmomPrimaryComponent{1., next, 1., 0.}}, 2}}};
    EXPECT_THROW((void) build_eqmom_quadrature(narrow, expanded, unresolved), std::invalid_argument);
}

TEST(EqmomCubeRootKernelTest, RejectsCubicResidualBelowNativeStockPrecision)
{
    constexpr double a = 0x1p-20;
    const double upper_root = 1 + a;
    const auto schema =
        family({beta(1., upper_root * upper_root * upper_root, 2, 3)}, 1., Lower::ClosedPhysicalMinimum);
    constexpr std::array kinds{cube_root_mass};
    const auto kernel = eqmom_test::with_coordinates(schema, kinds);
    const EqmomExpandedMoments expanded{analytical_moments(Kernel::Beta, {{1., .5}}, 0.)};
    const double root = 1 + a / 2;
    const auto stock = moles(root * root * root);
    ASSERT_EQ(invert_eqmom_moments(kernel, expanded).segments.front().status, Status::Dirac);
    const auto centered = eqmom_test::with_coordinates(kernel, kinds, centered_versions);
    EXPECT_EQ(invert_eqmom_moments(centered, expanded).segments.front().status, Status::Dirac);
    EXPECT_THROW((void) eqmom_pack_moments(centered, 1., stock, expanded), std::invalid_argument);
    try
    {
        (void) eqmom_pack_moments(kernel, 1., stock, expanded);
        FAIL() << "The native stock cannot resolve the omitted cubic term.";
    }
    catch (const std::invalid_argument& error)
    {
        EXPECT_NE(std::string_view{error.what()}.find("segment 0 order 3"), std::string_view::npos);
    }
    expect_block(expanded.moments, std::array{1., .5, .25, .125, .0625});
}

TEST(EqmomCubeRootKernelTest, OrderWeightedUncertaintyAdmitsAllOccupiedCubicSegments)
{
    const double lower_cut = .75 * .75 * .75, join_cut = 8.;
    const auto schema =
        family({beta(lower_cut, join_cut, 2, 3), tail(join_cut, 2, 3)}, 1., Lower::ClosedPhysicalMinimum);
    constexpr std::array kinds{cube_root_mass, cube_root_mass};
    const auto kernel = eqmom_test::with_coordinates(schema, kinds);
    EqmomExpandedMoments expanded;
    append(expanded, analytical_moments(Kernel::Beta, {{1., .5}}, 0.));
    append(expanded, analytical_moments(Kernel::ShiftedGamma, {{.25, .25}}, 0.));
    const double left_mass = 1.375 * 1.375 * 1.375;
    const double right_mass = .25 * 2.25 * 2.25 * 2.25;
    const auto native = moles(left_mass + right_mass);
    // Both segments are occupied so no vacant structural-zero fallback exists;
    // the lower-order cubic cross terms exceed the leading cubic term by >11x,
    // which rejected under a uniform 32-eps weight but is well-conditioned
    // under order-weighted coefficient uncertainty (8, 12, 16).
    const auto packed = eqmom_pack_moments(kernel, 1.25, native, expanded);
    EXPECT_EQ(packed.omitted_count_segment, 0u);
    EXPECT_EQ(packed.omitted_mass_moment_segment, 0u);
    const auto recovered = eqmom_unpack_moments(kernel, 1.25, native, packed);
    expect_block(recovered.moments, expanded.moments);
    EXPECT_TRUE(invert_eqmom_moments(kernel, recovered).valid());
}

TEST(EqmomMixedKernelTest, DefaultPhysicalSegmentsStoreRawFirstMoments)
{
    const auto schema = family({beta(0., 2., 1, 2), tail(2., 2, 3)}, 4.);
    EqmomExpandedMoments expanded;
    append(expanded, analytical_moments(Kernel::Beta, {{5., .5}}, 0., 3));
    append(expanded, analytical_moments(Kernel::ShiftedGamma, {{1., 2.}}, 0.));
    const auto native = moles(15.);
    const auto raw = eqmom_pack_moments(schema, 6., native, expanded);
    EXPECT_EQ(raw.omitted_count_segment, 0u);
    EXPECT_EQ(raw.omitted_mass_moment_segment, 1u);
    expect_relative(raw.extra_scalars.back(), 2.5);
    const auto recovered = eqmom_unpack_moments(schema, 6., native, raw);
    expect_block(recovered.moments, expanded.moments);
    const auto fit = invert_eqmom_moments(schema, recovered);
    ASSERT_TRUE(fit.valid());
    const auto rule = build_eqmom_quadrature(schema, recovered, fit);
    ASSERT_EQ(rule.points.size(), 2u);
    expect_relative(rule.points[0].physical_mass_kg, 1.);
    expect_relative(rule.points[1].physical_mass_kg, 10.);
}

TEST(EqmomMixedKernelTest, PositiveRareBinSurvivesInRawRetainedMoments)
{
    constexpr double rare = 0x1p-100;
    const auto schema = family({beta(0., 1., 2, 3), beta(1., 2., 1, 2)}, 1.);
    constexpr std::array kinds{cube_root_mass, physical_mass};
    const auto kernel = eqmom_test::with_coordinates(schema, kinds);
    EqmomExpandedMoments expanded;
    append(expanded, analytical_moments(Kernel::Beta, {{1., .75}}, 0.));
    append(expanded, analytical_moments(Kernel::Beta, {{rare, .5}}, 0., 3));
    // The positive rare bin is below the precision of both native totals.
    const auto native = moles(.421875);
    const auto shape = eqmom_pack_moments(kernel, 1., native, expanded);
    EXPECT_EQ(shape.omitted_count_segment, 0u);
    EXPECT_EQ(shape.omitted_mass_moment_segment, 0u);
    const auto recovered = eqmom_unpack_moments(kernel, 1., native, shape);
    expect_block(recovered.segment(schema, 1), std::array{rare, rare * .5, rare * .25});
    const auto fit = invert_eqmom_moments(kernel, recovered);
    ASSERT_TRUE(fit.valid());
    const auto rule = build_eqmom_quadrature(kernel, recovered, fit);
    ASSERT_EQ(rule.points.size(), 2u);
    expect_relative(rule.points[1].weight, rare);
    expect_relative(rule.points[1].physical_mass_kg, 1.5);
}

TEST(EqmomMixedKernelTest, AlternateEncodingRetainsAnUnresolvableLeadingCubicMoment)
{
    constexpr double a = 0x1p-20, upper_root = 1 + a;
    const double cut = upper_root * upper_root * upper_root;
    const auto schema = family({beta(1., cut, 2, 3), tail(cut, 1, 2)}, 1., Lower::ClosedPhysicalMinimum);
    constexpr std::array kinds{cube_root_mass, physical_mass};
    const auto kernel = eqmom_test::with_coordinates(schema, kinds);
    EqmomExpandedMoments expanded;
    append(expanded, analytical_moments(Kernel::Beta, {{1., .5}}, 0.));
    append(expanded, analytical_moments(Kernel::ShiftedGamma, {}, 0., 3));
    const double root = 1. + a / 2;
    // A rounded native value just above the nominal mass tests a positive,
    // unresolved cubic residual. The vacuum tail proves its own exact zero.
    const auto native = moles(std::nextafter(root * root * root, infinity));
    const auto shape = eqmom_pack_moments(kernel, 1., native, expanded);
    EXPECT_EQ(shape.omitted_count_segment, 0u);
    EXPECT_EQ(shape.omitted_mass_moment_segment, 1u);
    const auto recovered = eqmom_unpack_moments(kernel, 1., native, shape);
    expect_block(recovered.moments, expanded.moments);
    const auto fit = invert_eqmom_moments(kernel, recovered);
    ASSERT_TRUE(fit.valid());
    EXPECT_EQ(fit.segments[0].status, Status::Dirac);
    EXPECT_EQ(fit.segments[1].status, Status::Empty);
    const auto centered = eqmom_test::with_coordinates(kernel, kinds, centered_versions);
    const auto centered_shape = eqmom_pack_moments(centered, 1., native, expanded);
    EXPECT_EQ(centered_shape.omitted_count_segment, shape.omitted_count_segment);
    EXPECT_EQ(centered_shape.omitted_mass_moment_segment, shape.omitted_mass_moment_segment);
    EXPECT_EQ(centered_shape.extra_scalars, shape.extra_scalars);
    const auto centered_raw = eqmom_unpack_moments(centered, 1., native, centered_shape);
    expect_block(centered_raw.moments, expanded.moments);
    EXPECT_TRUE(invert_eqmom_moments(centered, centered_raw).valid());

    auto corrupted = shape;
    corrupted.extra_scalars.back() = 0x1p16;
    try
    {
        (void) eqmom_unpack_moments(kernel, 1., native, corrupted);
        FAIL() << "A negative mass residual cannot prove a structural zero.";
    }
    catch (const std::invalid_argument& error)
    {
        EXPECT_NE(std::string_view{error.what()}.find("negative"), std::string_view::npos);
    }
    expect_block(eqmom_unpack_moments(kernel, 1., native, shape).moments, expanded.moments);

    // Symmetric 1-ULP downward rounding also stays within the zero-pivot roundoff bound.
    const auto native_below = moles(std::nextafter(root * root * root, 0.));
    const auto shape_below = eqmom_pack_moments(kernel, 1., native_below, expanded);
    EXPECT_EQ(shape_below.omitted_count_segment, 0u);
    EXPECT_EQ(shape_below.omitted_mass_moment_segment, 1u);
    expect_block(eqmom_unpack_moments(kernel, 1., native_below, shape_below).moments, expanded.moments);
}

constexpr EqmomClosureVersions native_versions{
    .inversion = EqmomInversionVersion::StrictCentered, .packing = EqmomPackingVersion::NativeCubicBeta1};

EqmomSegmentSpec cubic_beta1(double lo = 0, double hi = 1, std::uint32_t order = 4)
{
    return {lo, hi, Kernel::Beta, 1, order, 11, cube_root_mass};
}

TEST(EqmomPackingTest, EmptyMixedFamilyRequiresZeroNativeAndStoredChannels)
{
    const auto schema = family({cubic_beta1(), tail(1., 2, 4)}, 1., Lower::OpenZero, native_versions);
    EqmomExpandedMoments expanded{std::vector<double>(8)};
    auto shape = eqmom_pack_moments(schema, 0., moles(0.), expanded);
    ASSERT_EQ(shape.extra_scalars, std::vector<double>(6));
    EXPECT_EQ(shape.omitted_count_segment, 0u);
    EXPECT_EQ(shape.omitted_mass_moment_segment, 0u);
    // The first local moment is retained explicitly even at zero count.
    expanded.moments[1] = -0.;
    const auto signed_shape = eqmom_pack_moments(schema, 0., moles(0.), expanded);
    EXPECT_TRUE(std::signbit(signed_shape.extra_scalars.front()));
    EXPECT_TRUE(std::signbit(eqmom_unpack_moments(schema, 0., moles(0.), signed_shape).moments[1]));
    expanded.moments[1] = 0.;
    for (unsigned i : {0u, 1u})
        for (unsigned j : {0u, 1u})
        {
            shape.omitted_count_segment = i;
            shape.omitted_mass_moment_segment = j;
            EXPECT_EQ(eqmom_unpack_moments(schema, 0., moles(0.), shape), expanded);
        }
    EXPECT_THROW((void) eqmom_unpack_moments(schema, 0., moles(1.), shape), std::invalid_argument);
    EXPECT_THROW((void) eqmom_pack_moments(schema, 0., moles(1.), expanded), std::invalid_argument);
    constexpr double tiny = std::numeric_limits<double>::denorm_min();
    for (double& x : expanded.moments)
    {
        x = tiny;
        EXPECT_THROW((void) eqmom_pack_moments(schema, 0., moles(0.), expanded), std::invalid_argument);
        x = 0.;
    }
    for (double& x : shape.extra_scalars)
    {
        x = tiny;
        EXPECT_THROW((void) eqmom_unpack_moments(schema, 0., moles(0.), shape), std::invalid_argument);
        x = 0.;
    }
    shape.omitted_count_segment = 2;
    EXPECT_THROW((void) eqmom_unpack_moments(schema, 0., moles(0.), shape), std::invalid_argument);
    shape.omitted_count_segment = 0;
    shape.extra_scalars.pop_back();
    EXPECT_THROW((void) eqmom_unpack_moments(schema, 0., moles(0.), shape), std::invalid_argument);
}

// Unit root width and lower root b give m=(b+x)^3. Form the curvature slot from
// independent rising factorials, rounding only after combining the two orders.
std::array<double, 3> native_triple(const ExactBlock& raw, double b)
{
    const Rational offset = 3 * Rational(b);
    return {raw[0].convert_to<double>(), raw[1].convert_to<double>(),
        Rational((offset * raw[2] + raw[3]) / (offset + 1)).convert_to<double>()};
}

TEST(EqmomCubicBeta1Test, PreservesLegacyCubicBeta2Gamma2BytesAndFingerprints)
{
    auto finite = beta(0, 2, 2, 4);
    auto gamma = tail(2, 2, 4);
    finite.coordinate = gamma.coordinate = cube_root_mass;
    // Independently encoded revision 2, little-endian fields. Only the inversion
    // tag differs between the two existing CompactShape closures.
    constexpr char legacy[] = "45514d4f4d020000006daf5b00568f4ab10700000000000000627562626c6573"
                              "000000000000e03f020000000000000007000000000000000000f03f030000000000000000000000"
                              "00000000000000000200000002000000020000000200000000000000"
                              "000000000000000000000000000000400000000002000000040000000b00000001000000"
                              "0000000000000040000000000000f07f0100000002000000040000001600000001000000";
    for (const auto versions : {EqmomClosureVersions{}, centered_versions})
    {
        const auto schema = family({finite, gamma}, .5, Lower::OpenZero, versions);
        const bool centered = versions.inversion == EqmomInversionVersion::StrictCentered;
        std::string expected = legacy;
        if (centered)
            expected[2 * 80 + 1] = '3';
        std::ostringstream bytes;
        bytes << std::hex << std::setfill('0');
        for (const auto byte : schema.canonical_bytes())
            bytes << std::setw(2) << std::to_integer<unsigned>(byte);
        EXPECT_EQ(bytes.str(), expected);
        EXPECT_EQ(schema.fingerprint(), centered ? 0x9233e3de87d39d03ULL : 0xeba08e662694bd52ULL);
    }
}

TEST(EqmomCubicBeta1Test, NativeVersionAndSupportedTuples)
{
    const auto spec = cubic_beta1();
    const auto schema = family({spec}, 1, Lower::OpenZero, native_versions);
    EXPECT_EQ(std::to_integer<unsigned>(schema.canonical_bytes()[5]), 2u);
    EXPECT_EQ(schema.fingerprint(), 0x4c583073c2195f67ULL);
    EXPECT_EQ(schema.max_quadrature_points(), 4u);
    EXPECT_EQ(schema.segment_mass_moment_order(0), 3u);
    EXPECT_EQ(schema.segment_native_mass_slot(0), 2u);
    EXPECT_TRUE(schema.segment_is_cubic_beta1(0));
    // The packet's x^3 underflows as a double, but its extensive curvature is normal.
    const eqmom_coordinate_detail::EqmomSegmentCoordinate coordinate{schema, 0};
    const auto packet = coordinate.native_packet(0x1p-500, 0x1p600);
    expect_block(std::span{packet}.first(3), std::array{0x1p600, 0x1p100, 0x1p-900});
    EXPECT_THROW((void) coordinate.project_raw_moments(std::span{packet}.first(3)), std::invalid_argument);
    const auto physical = family({beta(0, 1, 1, 2)});
    EXPECT_FALSE(physical.segment_is_cubic_beta1(0));
    EXPECT_EQ(physical.segment_native_mass_slot(0), 1u);

    for (const auto versions : {EqmomClosureVersions{}, centered_versions,
             EqmomClosureVersions{.packing = EqmomPackingVersion::NativeCubicBeta1},
             EqmomClosureVersions{
                 .inversion = EqmomInversionVersion::StrictCentered, .packing = static_cast<EqmomPackingVersion>(4)}})
        EXPECT_THROW((void) family({spec}, 1, Lower::OpenZero, versions), std::invalid_argument);
    for (auto order : {2u, 65u})
        EXPECT_THROW(
            (void) family({cubic_beta1(0, 1, order)}, 1, Lower::OpenZero, native_versions), std::invalid_argument);
    for (auto order : {3u, 64u})
        EXPECT_NO_THROW((void) family({cubic_beta1(0, 1, order)}, 1, Lower::OpenZero, native_versions));
    auto gamma1 = tail(1, 1, 4);
    gamma1.coordinate = cube_root_mass;
    EXPECT_THROW((void) family({spec, gamma1}, 1, Lower::OpenZero, native_versions), std::invalid_argument);
    EXPECT_THROW((void) family({spec, cubic_beta1(.5, 8), cubic_beta1(.75, 27)}, 1, Lower::OpenZero, native_versions),
        std::invalid_argument);
}

TEST(EqmomCubicBeta1Test, PacksOneThroughFourOccupiedBetasAndACubicGammaTail)
{
    for (std::size_t count = 1; count <= 4; ++count)
    {
        SCOPED_TRACE(count);
        std::vector<EqmomSegmentSpec> specs;
        EqmomExpandedMoments expanded;
        Rational kg = 0;
        double lower = 0;
        for (std::size_t r = 0; r < count; ++r)
        {
            const double b = static_cast<double>(r), upper = (b + 1) * (b + 1) * (b + 1);
            specs.push_back(cubic_beta1(lower, upper));
            lower = upper;
            const auto raw = exact_kernel(Kernel::Beta, 1., .5, .5);
            const auto triple = native_triple(raw, b);
            expanded.moments.insert(expanded.moments.end(), triple.begin(), triple.end());
            kg += oracle_mass(Kernel::Beta, cube_root_mass, b, raw);
        }
        specs.push_back(tail(lower, 2, 4));
        specs.back().coordinate = cube_root_mass;
        // A single tail atom at local x=1 and root scale 8 dominates the mass pivot.
        append(expanded, {.5, .5, .5, .5, .5});
        const double root = static_cast<double>(count) + 8;
        kg += Rational(.5 * root * root * root);
        const auto schema = family(specs, 512, Lower::OpenZero, native_versions);
        ASSERT_EQ(schema.total_moment_width(), 3 * count + 5);
        ASSERT_EQ(schema.extra_scalar_count(), 3 * count + 3);
        for (std::size_t r = 0; r <= count; ++r)
        {
            EXPECT_EQ(schema.moment_width(r), r == count ? 5u : 3u);
            EXPECT_EQ(schema.moment_offset(r), 3 * r);
            EXPECT_EQ(schema.sample_offset(r), 4 * r);
            EXPECT_EQ(schema.segment_native_mass_slot(r), r == count ? 3u : 2u);
            EXPECT_EQ(schema.segment_mass_moment_order(r), 3u);
        }
        const double number = static_cast<double>(count) + .5;
        const auto stock = moles(kg.convert_to<double>());
        const auto packed = eqmom_pack_moments(schema, number, stock, expanded);
        ASSERT_EQ(packed.extra_scalars.size(), 3 * count + 3);
        EXPECT_EQ(packed.omitted_count_segment, 0u);
        EXPECT_EQ(packed.omitted_mass_moment_segment, count);
        for (std::size_t r = 0; r < count; ++r)
            EXPECT_EQ(packed.extra_scalars[2 * count + 3 + r], expanded.segment(schema, r)[2]);
        const auto recovered = eqmom_unpack_moments(schema, number, stock, packed);
        expect_block(recovered.moments, expanded.moments);
        const auto fit = invert_eqmom_moments(schema, recovered);
        ASSERT_TRUE(fit.valid());
        for (std::size_t r = 0; r < count; ++r)
            EXPECT_EQ(fit.segments[r].status, Status::OneKernel);
        EXPECT_EQ(fit.segments.back().status, Status::Dirac);
        EXPECT_EQ(build_eqmom_quadrature(schema, recovered, fit).points.size(), 4 * count + 1);
    }
}

TEST(EqmomCubicBeta1Test, ExactBetaIntegralsAcrossWidthsOffsetsAndStockScales)
{
    struct Sample
    {
        double b, number, mean, sigma;
    };
    for (const auto [b, number, mean, sigma] :
        {Sample{0, 1, .375, .125}, Sample{1, 0x1p-300, .75, 16}, Sample{0, 0x1p300, 0x1p-32, 0x1p-33},
            Sample{1, 3, 1 - 0x1p-20, .25}, Sample{0, 0x1p450, 0x1p-315, 0x1p-315}, Sample{1, 1, 0x1p-38, 0x1p-40}})
    {
        SCOPED_TRACE(::testing::Message() << "b=" << b << " p=" << mean << " sigma=" << sigma);
        const auto schema = family({cubic_beta1(b, b == 0 ? 1 : 8)}, 1,
            b == 0 ? Lower::OpenZero : Lower::ClosedPhysicalMinimum, native_versions);
        const auto raw = exact_kernel(Kernel::Beta, number, mean, sigma);
        const auto triple = native_triple(raw, b);
        const double kg = oracle_mass(Kernel::Beta, cube_root_mass, b, raw).convert_to<double>();
        const eqmom_coordinate_detail::EqmomSegmentCoordinate coordinate{schema, 0};
        const auto projected = coordinate.project_raw_moments(rounded_block(raw));
        expect_block(std::span{projected}.first(3), triple);
        const auto packet = coordinate.native_packet(mean, number);
        expect_block(std::span{packet}.first(3), native_triple(exact_kernel(Kernel::Beta, number, mean, 0), b));

        const auto fit = invert_eqmom_segment(schema, 0, triple);
        ASSERT_EQ(fit.status, Status::OneKernel);
        ASSERT_EQ(fit.active_components, 1u);
        expect_certificate(fit, 3);
        const auto& component = fit.components[0];
        EXPECT_GT(component.width, 0.);
        EXPECT_LT(component.local_mean, 1.);
        expect_relative(component.local_mean, mean, 512 * epsilon);
        expect_relative(component.weight * component.physical_mean_kg, kg, 512 * epsilon);
        const auto forward = exact_kernel(Kernel::Beta, component.weight, component.local_mean, component.width);
        expect_block(native_triple(forward, b), triple, 512 * epsilon);
        expect_relative(oracle_mass(Kernel::Beta, cube_root_mass, b, forward).convert_to<double>(), kg, 512 * epsilon);
        if (mean <= .75)
            expect_relative(component.width, sigma, 512 * epsilon);
    }
}

TEST(EqmomCubicBeta1Test, ResolvesSymmetricBetaNearBothRankBoundaries)
{
    // With b=0 and p=1/2, Z=E[X^3]=1/8+3t/8 by symmetry.
    // These dyadic inputs determine t exactly even next to the upper chord.
    const auto schema = family({cubic_beta1()}, 1, Lower::OpenZero, native_versions);
    for (const double t : {0x1p-40, 1 - 0x1p-40})
    {
        const std::array triple{1., .5, .125 + .375 * t};
        const auto fit = invert_eqmom_segment(schema, 0, triple);
        ASSERT_EQ(fit.status, Status::OneKernel);
        ASSERT_EQ(fit.active_components, 1u);
        expect_certificate(fit, 3);
        expect_relative(fit.components[0].width, t / (1 - t), 512 * epsilon);
    }
    EXPECT_EQ(invert_eqmom_segment(schema, 0, std::array{1., .5, .125}).status, Status::Dirac);
    EXPECT_EQ(invert_eqmom_segment(schema, 0, std::array{0., 0., 0.}).status, Status::Empty);
    for (const auto triple : {std::array{1., 0., 0.}, std::array{1., .5, .125 - 0x1p-36}, std::array{1., .5, .5},
             std::array{1., .5, .5 + 0x1p-36}, std::array{1., 1., 1.}})
        EXPECT_FALSE(invert_eqmom_segment(schema, 0, triple).valid());
}

TEST(EqmomCubicBeta1Test, DistinguishesRoundedAtomFromUnresolvedGapAndPublishedMassLoss)
{
    const auto shifted = family({cubic_beta1(8, 27)}, 1, Lower::ClosedPhysicalMinimum, native_versions);
    const eqmom_coordinate_detail::EqmomSegmentCoordinate coordinate{shifted, 0};
    auto atom = native_triple(exact_kernel(Kernel::Beta, 1., .12, 0.), 2.);
    // Rounding 6*x^2+x^3 before dividing by 7 lands one ULP too high.
    EXPECT_EQ(coordinate.native_packet(.12, 1.)[2], atom[2]);
    EXPECT_EQ(invert_eqmom_segment(shifted, 0, atom).status, Status::Dirac);
    atom[2] = std::nextafter(atom[2], 1.);
    EXPECT_EQ(invert_eqmom_segment(shifted, 0, atom).status, Status::IllConditioned);
    EXPECT_THROW((void) coordinate.segment_mass_kg(atom), std::invalid_argument);

    const auto unit = family({cubic_beta1()}, 1, Lower::OpenZero, native_versions);
    // Exact dyadic product N*p^3 rounded directly to the subnormal lattice.
    // Rounding p^3 first would move this atom up by one quantum.
    std::array subnormal{0x1p-1019, 0x1.47ae147ae147bp-1021, 0x0.431bde82d7b63p-1022};
    EXPECT_EQ(invert_eqmom_segment(unit, 0, subnormal).status, Status::Dirac);
    subnormal[2] = std::nextafter(subnormal[2], 1.);
    EXPECT_EQ(invert_eqmom_segment(unit, 0, subnormal).status, Status::IllConditioned);

    // With p=3/8 and sigma=1/8 the exact mean kg is 2^-1050 / 12.
    // The published double loses a third of a subnormal quantum.
    const auto tiny = family({cubic_beta1(0, 0x1p-1050)}, 1, Lower::OpenZero, native_versions);
    EXPECT_EQ(invert_eqmom_segment(tiny, 0, std::array{1., .375, 1. / 12}).status, Status::ReconstructionFailure);
}

TEST(EqmomCubicBeta1Test, ConservativePositiveMixingDistinguishesIdenticalRawSecondMoments)
{
    const auto schema = family({cubic_beta1()}, 1, Lower::OpenZero, native_versions);
    const eqmom_coordinate_detail::EqmomSegmentCoordinate coordinate{schema, 0};
    const auto left = coordinate.native_packet(.125, 1.);
    const auto right = coordinate.native_packet(.625, 1.);
    EqmomExpandedMoments mixed;
    for (std::size_t k = 0; k < 3; ++k)
        mixed.moments.push_back(.5 * left[k] + .5 * right[k]);
    // Equal-volume mixing of these atoms and Beta(33/32,55/32) both give
    // M1=3/8 and M2=13/64. Only M3 differentiates their physical kg stocks.
    constexpr double kg = 63. / 512;
    expect_block(mixed.moments, std::array{1., .375, kg});
    const auto same_second = exact_kernel(Kernel::Beta, 1, .375, 4. / 11);
    expect_relative(same_second[2].convert_to<double>(), 13. / 64);
    EXPECT_GT(same_second[3].convert_to<double>(), kg * 1.05);
    const auto shape = eqmom_pack_moments(schema, 1, moles(kg), mixed);
    const auto recovered = eqmom_unpack_moments(schema, 1, moles(kg), shape);
    expect_block(recovered.moments, mixed.moments);
    const auto fit = invert_eqmom_moments(schema, recovered);
    ASSERT_EQ(fit.segments.at(0).status, Status::OneKernel);
    expect_certificate(fit.segments[0], 3);
    expect_relative(fit.segments[0].components[0].physical_mean_kg, kg, 512 * epsilon);
    const auto rule = build_eqmom_quadrature(schema, recovered, fit);
    ASSERT_EQ(rule.points.size(), 4u);
    Sum measured;
    for (const auto& point : rule.points)
        measured += point.weight * point.physical_mass_kg;
    expect_relative(measured.value(), kg, 4096 * epsilon);
    auto forged = fit;
    auto& segment = forged.segments[0];
    segment.status = Status::TwoKernels;
    segment.active_components = 2;
    segment.components[0].weight *= .5;
    segment.components[1] = segment.components[0];
    EXPECT_THROW((void) build_eqmom_quadrature(schema, recovered, forged), std::invalid_argument);
}

TEST(EqmomCubicBeta1Test, Run31SubnormalSecondaryWeightsReconstructNativeStocks)
{
    // Run 31, Step 10, cell 24528, adaptive node 6144. Isolate the 50 µm segment
    // with its captured cuts, the passing full trial and the rejected first half.
    constexpr double lower = 1.9664574287000397e-16, upper = 4.4078864244546934e-14;
    const auto schema = family({cubic_beta1(lower, upper)}, 1., Lower::ClosedPhysicalMinimum, native_versions);
    struct Trial
    {
        const char* label;
        std::array<double, 3> moments;
    };
    constexpr std::array trials{
        Trial{"full_step", {3.1011014464201572e-313, 6.2807265197283454e-317, 6.9613849499031638e-321}},
        Trial{"first_half", {1.5494852718058762e-313, 3.1364255566668179e-317, 3.4831628031807881e-321}}};

    constexpr double quantum = std::numeric_limits<double>::denorm_min();
    const Rational b(std::cbrt(lower)), a = Rational(std::cbrt(upper)) - b;
    const Rational curvature_factor = 3 * b + a;
    for (const auto& [label, moments] : trials)
    {
        SCOPED_TRACE(label);
        const EqmomExpandedMoments expanded{{moments.begin(), moments.end()}};
        const auto fit = invert_eqmom_moments(schema, expanded);
        ASSERT_EQ(fit.segments.at(0).status, Status::OneKernel);
        const auto rule = build_eqmom_quadrature(schema, expanded, fit);
        ASSERT_EQ(rule.segment(0).size(), 4u);

        // Work in units of denorm_min so the kg contraction remains representable.
        const std::array target{moments[0] / quantum, moments[1] / quantum, moments[2] / quantum};
        std::array<double, 3> measured{};
        Rational measured_kg = 0;
        for (const auto& point : rule.segment(0))
        {
            EXPECT_GT(point.weight, 0.);
            const double ticks = point.weight / quantum;
            const Rational x(point.local_coordinate), wx = Rational(ticks) * x;
            const Rational curvature = wx * x * (3 * b + a * x) / curvature_factor;
            // Each native packet is rounded to the subnormal lattice as it is stored.
            measured[0] += ticks;
            measured[1] += std::nearbyint(wx.convert_to<double>());
            measured[2] += std::nearbyint(curvature.convert_to<double>());
            measured_kg += Rational(ticks) * Rational(point.physical_mass_kg);
        }
        expect_block(measured, target, 4096 * epsilon);
        const Rational expected_kg = Rational(lower) * Rational(target[0]) + 3 * b * b * a * Rational(target[1]) +
                                     a * a * curvature_factor * Rational(target[2]);
        const auto relative_error =
            (boost::multiprecision::abs(measured_kg - expected_kg) / expected_kg).convert_to<double>();
        EXPECT_LE(relative_error, 1e-12);
        std::ostringstream report;
        report << std::setprecision(std::numeric_limits<double>::max_digits10) << relative_error;
        RecordProperty(std::string(label) + "_relative_mass_error", report.str());
    }
}

TEST(EqmomCubicBeta1Test, UpwindMixingOfTwoContinuousShiftedBetasPreservesDyadicStocks)
{
    const auto schema = family({cubic_beta1(1, 8)}, 1, Lower::ClosedPhysicalMinimum, native_versions);
    // One uniform bubble and five Beta(3,1) bubbles. Integrating densities
    // 1 and 3*x^2 against phi=(3*x^2+x^3)/4 gives 5/16 and 23/40.
    const std::array left{1., .5, 5. / 16}, right{5., 3.75, 23. / 8};
    for (const auto& block : {left, right})
        ASSERT_EQ(invert_eqmom_segment(schema, 0, block).status, Status::OneKernel);
    EqmomExpandedMoments mixed;
    for (std::size_t k = 0; k < left.size(); ++k)
        mixed.moments.push_back(.25 * left[k] + .75 * right[k]);
    // Integral of (1+x)^3 against the mixed density .25 + 11.25*x^2.
    constexpr double kg = 21.75;
    const auto shape = eqmom_pack_moments(schema, 4., moles(kg), mixed);
    const auto recovered = eqmom_unpack_moments(schema, 4., moles(kg), shape);
    EXPECT_EQ(recovered.moments, (std::vector<double>{4., 47. / 16, 143. / 64}));
    EXPECT_EQ(
        (eqmom_coordinate_detail::EqmomSegmentCoordinate{schema, 0}.native_segment_mass_kg(recovered.moments)), kg);
    const auto fit = invert_eqmom_segment(schema, 0, recovered.moments);
    ASSERT_EQ(fit.status, Status::OneKernel);
    expect_certificate(fit, 3);
    expect_relative(fit.components[0].physical_mean_kg * fit.components[0].weight, kg, 512 * epsilon);
}

TEST(EqmomCubicBeta1Test, InitialAndMigratedAtomsKeepTheirCurvatureAndCutOwnership)
{
    const auto schema =
        family({cubic_beta1(1, 8), cubic_beta1(8, 27)}, 1, Lower::ClosedPhysicalMinimum, native_versions);
    const auto shape = eqmom_initialize_monodisperse(schema, 2, moles(6.75));
    const auto initial = eqmom_unpack_moments(schema, 2, moles(6.75), shape);
    // Two atoms at x=1/2 give Z=2*(3/4+1/8)/4.
    expect_block(initial.segment(schema, 0), std::array{2., 1., .4375});
    EXPECT_EQ(invert_eqmom_moments(schema, initial).segments.at(0).status, Status::Dirac);
    const std::array atoms{QbmmAtom{2., 3.375}, QbmmAtom{1., 8.}};
    const auto migrated = eqmom_migrate_mass_pivots(schema, 3, moles(14.75), atoms);
    const auto both = eqmom_unpack_moments(schema, 3, moles(14.75), migrated);
    expect_block(both.segment(schema, 0), initial.segment(schema, 0));
    expect_block(both.segment(schema, 1), std::array{1., 0., 0.});
    const auto fit = invert_eqmom_moments(schema, both);
    EXPECT_EQ(fit.segments[0].status, Status::Dirac);
    EXPECT_EQ(fit.segments[1].status, Status::EndpointDirac);
    const std::array excess{QbmmAtom{1., 1.}, QbmmAtom{1., 3.375}};
    EXPECT_THROW((void) eqmom_migrate_mass_pivots(schema, 2, moles(4.375), excess), std::invalid_argument);
}

TEST(EqmomCubicBeta1Test, HybridReductionOnlyActsOnTheFiveOrderSibling)
{
    auto wide = beta(1, 8, 2, 4);
    wide.coordinate = cube_root_mass;
    auto gamma = tail(8, 2, 4);
    gamma.coordinate = cube_root_mass;
    const auto hybrid = family({cubic_beta1(), wide, gamma}, 1, Lower::OpenZero, native_versions);
    EXPECT_EQ(hybrid.total_moment_width(), 13u);
    EXPECT_EQ(hybrid.extra_scalar_count(), 11u);
    EXPECT_EQ(hybrid.moment_offset(2), 8u);
    EXPECT_EQ(hybrid.segment_native_mass_slot(2), 3u);
    // At tail x=1 the largest mass slot contributes only 1 kg of 30.5.
    // Its propagated uncertainty exceeds 256 eps even for these dyadic inputs.
    std::array pivots{QbmmAtom{1., .125}, QbmmAtom{1., 3.375}, QbmmAtom{1., 27.}};
    EXPECT_THROW((void) eqmom_migrate_mass_pivots(hybrid, 3., moles(30.5), pivots), std::invalid_argument);
    // At tail x=2 the cubic contribution is 8 kg and all three atoms resolve.
    pivots[2].mass_over_scale = 64.;
    const auto migrated = eqmom_migrate_mass_pivots(hybrid, 3., moles(67.5), pivots);
    const auto atoms = eqmom_unpack_moments(hybrid, 3., moles(67.5), migrated);
    const auto rule = build_eqmom_quadrature(hybrid, atoms, invert_eqmom_moments(hybrid, atoms));
    ASSERT_EQ(rule.points.size(), 3u);
    for (std::size_t r = 0; r < pivots.size(); ++r)
        expect_relative(rule.points[r].physical_mass_kg, pivots[r].mass_over_scale);

    // Reuse the existing offset reduction's physical tail as the mass pivot.
    const auto schema = family({cubic_beta1(), wide, tail(8, 1, 2)}, 1, Lower::OpenZero, native_versions);
    EXPECT_EQ(schema.segment_native_mass_slot(1), 3u);
    EXPECT_FALSE(schema.segment_is_cubic_beta1(1));
    EXPECT_EQ(schema.moment_offset(2), 8u);
    const auto target = rounded_mixture(reduction_mixture(), 1);
    const auto native = native_triple(exact_kernel(Kernel::Beta, .125, .375, .25), 0);
    EqmomExpandedMoments expanded{{native.begin(), native.end()}};
    expanded.moments.insert(expanded.moments.end(), target.begin(), target.end());
    append(expanded, analytical_moments(Kernel::ShiftedGamma, {{.25, 128.}}, 1., 3));
    const auto kg = oracle_mass(Kernel::Beta, cube_root_mass, 1, exact_block(target));
    const auto stock = moles(Rational(kg + 34 + Rational(native[2])).convert_to<double>());
    const auto shape = eqmom_pack_moments(schema, 1.375, stock, expanded);
    const auto recovered = eqmom_unpack_moments(schema, 1.375, stock, shape);
    expect_block(recovered.moments, expanded.moments);
    const auto declined = propose_eqmom_mass_preserving_beta1(schema, 1.375, stock, recovered, 0, reduction_band);
    EXPECT_EQ(declined.receipt.reason, ReductionReason::UnsupportedKernel);
    EXPECT_FALSE(declined.candidate);
    const auto result = propose_eqmom_mass_preserving_beta1(schema, 1.375, stock, recovered, 1, reduction_band);
    ASSERT_EQ(result.receipt.reason, ReductionReason::Accepted);
    ASSERT_TRUE(result.candidate);
    EXPECT_TRUE(std::ranges::equal(result.candidate->expanded.segment(schema, 0), native));
}

EqmomPopulationSchema projected_annular_schema()
{
    const auto base = eqmom_test::annular_source_schema();
    const auto catalog = std::make_shared<const SpeciesCatalog>(base.catalog());
    const double minimum = base.segments()[0].lower_mass_kg, split = base.segments()[0].upper_mass_kg;
    const double first = split / 15625, second = split / 125;
    std::vector specs{
        cubic_beta1(minimum, first), cubic_beta1(first, second), cubic_beta1(second, split), base.segments()[1]};
    // The constructor takes an absolute root fraction. Recompute each fraction
    // from the previous overlap's lower root to place all three starts at u=.75.
    double lower = std::cbrt(minimum);
    std::array<double, 3> fractions;
    for (std::size_t r = 0; r < fractions.size(); ++r)
    {
        const double upper = std::cbrt(specs[r].upper_mass_kg);
        lower += .75 * (upper - lower);
        fractions[r] = lower / upper;
    }
    return {catalog, catalog->fingerprint(), base.population(), PhaseBinding{}, base.mass_scale_kg(), {{7, 1.}},
        make_eqmom_overlapping_segments(specs, fractions), base.lower_boundary_policy(), base.upper_boundary_policy(),
        native_versions};
}

struct ProjectedStep12
{
    std::array<double, 3> triple;
    double kg, sigma, squared_kg;
};

// Step 12 cell 24457, PRE and unreduced FIRST HALF Beta blocks above, excluding
// Gamma. Using 90 decimal digits, rescale each old order k by (a50/a2)^k.
// Bisect sigma against the original cubic contraction, then integrate (b+a2*x)^6
// by the binomial theorem and Beta rising factorials. Round once per output.
constexpr std::array projected_step12{ProjectedStep12{{29082496710.468906, 1590100351.295223, 25120987.97312575},
                                          9.708401173680863e-11, .025643335443321518, 9.802304694720537e-31},
    ProjectedStep12{{29096038553.461323, 1590206532.0412169, 25132444.753756348}, 9.712011618499835e-11,
        .025682901440615056, 9.820042733780938e-31}};

TEST(EqmomCubicBeta1Test, ProjectedStep12PreAndFirstHalfCertifyDegreeSixAtOrderFour)
{
    const auto schema = projected_annular_schema();
    ASSERT_EQ(schema.total_moment_width(), 14u);
    EXPECT_EQ(schema.extra_scalar_count(), 12u);
    for (std::size_t r = 0; r < 3; ++r)
    {
        const eqmom_coordinate_detail::EqmomSegmentCoordinate donor{schema, r};
        expect_relative(donor.physical_mass_kg_to_local(schema.segments()[r + 1].lower_mass_kg), .75);
    }
    const double b = std::cbrt(schema.segments()[0].lower_mass_kg);
    const double a = std::cbrt(schema.segments()[0].upper_mass_kg) - b;
    for (const auto& [triple, kg, sigma, squared_kg] : projected_step12)
    {
        SCOPED_TRACE(kg);
        EqmomExpandedMoments expanded{std::vector<double>(schema.total_moment_width())};
        std::ranges::copy(triple, expanded.moments.begin());
        const std::array stock{kg / .002};
        const auto shape = eqmom_pack_moments(schema, triple[0], stock, expanded);
        EXPECT_EQ(shape.omitted_mass_moment_segment, 0u);
        const auto recovered = eqmom_unpack_moments(schema, triple[0], stock, shape);
        expect_block(recovered.moments, expanded.moments);
        const auto fit = invert_eqmom_moments(schema, recovered);
        const auto& primary = fit.segments.at(0);
        ASSERT_EQ(primary.status, Status::OneKernel);
        ASSERT_EQ(primary.active_components, 1u);
        expect_certificate(primary, 3);
        const auto& component = primary.components[0];
        expect_relative(component.width, sigma, 512 * epsilon);
        expect_relative(component.weight * component.physical_mean_kg, kg, 512 * epsilon);
        const auto rule = build_eqmom_quadrature(schema, recovered, fit);
        ASSERT_EQ(rule.segment(0).size(), 4u);
        EXPECT_LE(rule.max_relative_moment_error, 4096 * epsilon);
        EXPECT_LE(rule.relative_mass_errors.at(0), 4096 * epsilon);
        Sum number, first, curvature, mass, square;
        double previous = schema.segments()[0].lower_mass_kg;
        for (const auto& point : rule.segment(0))
        {
            const double x = point.local_coordinate, m = point.physical_mass_kg, w = point.weight;
            EXPECT_GT(w, 0.);
            EXPECT_GT(m, previous);
            EXPECT_LT(m, schema.segments()[0].upper_mass_kg);
            previous = m;
            number += w;
            first += w * x;
            curvature += w * x * x * (3 * b + a * x) / (3 * b + a);
            mass += w * m;
            square += w * m * m;
        }
        expect_block(std::array{number.value(), first.value(), curvature.value()}, triple, 4096 * epsilon);
        expect_relative(mass.value(), kg, 4096 * epsilon);
        expect_relative(square.value(), squared_kg, 4096 * epsilon);
    }
}

TEST(EqmomCubicBeta1Test, AlternateMassPivotPreservesAtomicRankInsidePackingTolerance)
{
    // A unit atom at x=1/2 on [0,1) and 1/32 of a uniform distribution on
    // the next root interval. The latter has E[(1+x)^3]=15/4 and E[phi]=5/16.
    const auto schema = family({cubic_beta1(), cubic_beta1(1, 8)}, 1, Lower::OpenZero, native_versions);
    const EqmomExpandedMoments expanded{{1., .5, .125, 1. / 32, 1. / 64, 5. / 512}};
    const double number = 33. / 32;
    // A tiny positive kg discrepancy is within the componentwise certificate
    // for both pivots, but on the atom it introduces a resolved Jensen gap.
    constexpr double delta = 0x1p-49;
    ASSERT_EQ(invert_eqmom_segment(schema, 0, std::array{1., .5, .125 + delta}).status, Status::OneKernel);
    const auto stock = moles(31. / 128 + delta);
    const auto shape = eqmom_pack_moments(schema, number, stock, expanded);
    EXPECT_EQ(shape.omitted_mass_moment_segment, 1u);
    const auto recovered = eqmom_unpack_moments(schema, number, stock, shape);
    expect_block(recovered.moments, expanded.moments);
    const auto fit = invert_eqmom_moments(schema, recovered);
    EXPECT_EQ(fit.segments[0].status, Status::Dirac);
    EXPECT_EQ(fit.segments[1].status, Status::OneKernel);

    const auto single = family({cubic_beta1()}, 1, Lower::OpenZero, native_versions);
    EXPECT_THROW((void) eqmom_pack_moments(single, 1, moles(.125 + delta), {{1., .5, .125}}), std::invalid_argument);
}

TEST(EqmomCubicBeta1Test, TinyStationaryReceiverSurvivesBothDominantStockUpdatesExactly)
{
    const auto schema = projected_annular_schema();
    // At x=.5 the second segment's packet carries about 1e-33 kg. Neither
    // its count nor its mass is resolvable by subtraction from the family total.
    const auto packet = eqmom_coordinate_detail::EqmomSegmentCoordinate{schema, 1}.native_packet(.5, 0x1p-56);
    const auto receiver = std::span{packet}.first(3);
    ASSERT_TRUE(std::ranges::all_of(receiver, [](double x) { return x > 0; }));
    for (const auto& state : projected_step12)
    {
        EqmomExpandedMoments expanded{std::vector<double>(schema.total_moment_width())};
        std::ranges::copy(state.triple, expanded.segment(schema, 0).begin());
        std::ranges::copy(receiver, expanded.segment(schema, 1).begin());
        const std::array stock{state.kg / .002};
        const auto shape = eqmom_pack_moments(schema, state.triple[0], stock, expanded);
        EXPECT_EQ(shape.omitted_count_segment, 0u);
        EXPECT_EQ(shape.omitted_mass_moment_segment, 0u);
        const auto recovered = eqmom_unpack_moments(schema, state.triple[0], stock, shape);
        EXPECT_TRUE(std::ranges::equal(recovered.segment(schema, 1), receiver));
        EXPECT_EQ(invert_eqmom_moments(schema, recovered).segments.at(1).status, Status::Dirac);
    }
}

} // namespace
} // namespace SimpleFluid::Reacting
