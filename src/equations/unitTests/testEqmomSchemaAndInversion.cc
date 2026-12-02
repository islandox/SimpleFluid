/** @file testEqmomSchemaAndInversion.cc
 * @brief Sectional mass coordinates, continuous reconstruction and canonical stock reconciliation.
 */
#include "equations/EqmomQuadrature.hh"
#include "equations/QbmmMoments.hh"
#include "equations/details/EqmomSegmentCoordinate.hh"
#include "utils/CompensatedSum.hh"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <ranges>
#include <span>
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

EqmomPopulationSchema family(std::vector<EqmomSegmentSpec> specs, double scale = 1., Lower lower = Lower::OpenZero)
{
    const auto catalog = make_catalog();
    const auto upper =
        !specs.empty() && std::isfinite(specs.back().upper_mass_kg) ? Upper::FiniteOutletRequired : Upper::Unbounded;
    return {catalog, catalog->fingerprint(), "bubbles", PhaseBinding{}, scale, {{7, 1.}, {3, 0.}}, std::move(specs),
        lower, upper};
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

TEST(EqmomSchemaTest, CanonicalV1BytesAndFingerprint)
{
    const auto schema = family({beta(0, 2, 1, 2), tail(2, 2, 3)}, .5);
    constexpr char expected[] =
        "45514d4f4d01000000"                                                               // Magic and revision.
        "6daf5b00568f4ab10700000000000000627562626c6573"                                   // Catalog and family name.
        "000000000000e03f020000000000000007000000000000000000f03f030000000000000000000000" // Scale and fractions.
        "00000000000000000100000001000000010000000200000000000000"          // Boundaries, versions, and segment count.
        "000000000000000000000000000000400000000001000000020000000b000000"  // Beta.
        "0000000000000040000000000000f07f01000000020000000300000016000000"; // Shifted Gamma.
    constexpr char hex[] = "0123456789abcdef";
    std::string actual;
    for (const auto byte : schema.canonical_bytes())
    {
        const auto value = std::to_integer<unsigned>(byte);
        actual += hex[value >> 4];
        actual += hex[value & 15];
    }
    EXPECT_EQ(actual, expected);
    EXPECT_EQ(schema.fingerprint(), 0x5f440bf251a8009aULL);
    const auto versions = schema.closure_versions();
    EXPECT_EQ(versions.inversion, 1u);
    EXPECT_EQ(versions.quadrature, 1u);
    EXPECT_EQ(versions.packing, 1u);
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
    expect_relative(schema.segment_width_kg(1), 3.);
    expect_relative(schema.segment_width_kg(2), 0.5);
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
    EXPECT_THROW(family({beta(0, 0x1p-800, 1, 2)}, 0x1p800), std::invalid_argument);
    EXPECT_THROW(family({tail(0x1p800, 1, 2)}, 0x1p-800, Lower::ClosedPhysicalMinimum), std::invalid_argument);
    for (double invalid : {0., -1., infinity})
        EXPECT_THROW(family({tail(0, 1, 2)}, invalid), std::invalid_argument);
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
                expect_relative(
                    pt.physical_mass_kg, std::fma(schema.segment_width_kg(r), pt.local_coordinate, spec.lower_mass_kg));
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
                auto components = segment.components;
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
        EXPECT_EQ(compact.omitted_first_moment_segment, 0u);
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
        EXPECT_EQ(compact.omitted_first_moment_segment, tied ? 0u : 1u);
        const std::array expected_scalars{expanded.moments[2], expanded.moments[5], expanded.moments[6],
            expanded.moments[7], expanded.moments[10], 2., 1., 1., .25};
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

TEST(EqmomPackingTest, RareBinSurvivesRoundedMajorityCountAtLargePositiveMassOffset)
{
    constexpr double base = 0x1p40, rare = 0x1p-54;
    const auto schema =
        family({beta(base, base + 1, 1, 2), beta(base + 1, base + 3, 1, 2)}, 3., Lower::ClosedPhysicalMinimum);
    EqmomExpandedMoments expanded;
    append(expanded, analytical_moments(Kernel::Beta, {{rare, .5}}, 0., 3));
    append(expanded, analytical_moments(Kernel::Beta, {{1., .5}}, 0., 3));
    // Native N=round(1+rare) and native mass=round((base+2)+(base+.5)*rare).
    // Subtracting separate offset products using the recovered majority count loses about 2^-14 in its first moment.
    const auto compact = eqmom_pack_moments(schema, 1., moles(base + 2), expanded);
    EXPECT_EQ(compact.omitted_count_segment, 1u);
    EXPECT_EQ(compact.omitted_first_moment_segment, 1u);
    const auto recovered = eqmom_unpack_moments(schema, 1., moles(base + 2), compact);
    expect_block(recovered.moments, expanded.moments);
    EXPECT_GT(recovered.segment(schema, 0)[1], 0.);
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
} // namespace
} // namespace SimpleFluid::Reacting
