/**
 * @file testMeshToMeshTransferPolygon.cc
 * @brief Exact annular-sector overlaps with straight polygonal extrusions.
 */

#include <gtest/gtest.h>

#include "fields/MeshToMeshTransfer.hh"
#include "fields/details/MeshTransferPolygon.hh"
#include "geometry/MeshReorderingFactory.hh"
#include "geometry/mesh/MultiRegionMesh.hh"
#include "utils/testing_environment.hh"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <memory>
#include <numbers>
#include <utility>
#include <vector>

namespace
{
using Pack = SimpleFluid::DefaultTpetraTypes;
using Handle = SimpleFluid::MeshHandle<Pack>;
using Transfer = SimpleFluid::MeshToMeshTransfer<Pack>;
using Options = SimpleFluid::MeshToMeshTransferOptions;
using Quantity = SimpleFluid::MeshToMeshQuantity;
using ScalarField = SimpleFluid::ScalarCellFieldStored<Pack>;
using LO = Pack::local_ordinal_type;
namespace Meshes = SimpleFluid::Meshes;

testing::Environment* const polygon_environment = testing::AddGlobalTestEnvironment(new utils_test::KokkosEnvironment);

Options partial_polygon_options()
{
    Options options;
    options.method = SimpleFluid::MeshToMeshTransferMethod::ConservativeCellAverage;
    options.coverage_mode = SimpleFluid::MeshToMeshCoverageMode::AllowPartial;
    return options;
}

SimpleFluid::SP<Handle> polygon_mesh(const SimpleFluid::Arr<Handle::Vec3>& points,
    const SimpleFluid::Arr<SimpleFluid::Arr<unsigned>>& cells, bool composite = false,
    const SimpleFluid::ArrReal& z = {0., 1.})
{
    auto native = std::make_shared<Handle::SemiStructured>(points, cells, z);
    if (!composite)
        return std::make_shared<Handle>(native);
    auto geometry = std::make_shared<Handle::MultiRegion>(
        std::vector<Handle::MultiRegion::Region>{Meshes::native_region("polygon", native)},
        std::vector<Handle::MultiRegion::Interface>{});
    return std::make_shared<Handle>(geometry);
}

SimpleFluid::SP<Handle> quarter_annulus(double inner = 0.5, double outer = 1.0, bool split_angle = false)
{
    const double pi = std::numbers::pi;
    SimpleFluid::ArrReal theta =
        split_angle ? SimpleFluid::ArrReal{0.0, pi / 4.0, pi / 2.0} : SimpleFluid::ArrReal{0.0, pi / 2.0};
    return std::make_shared<Handle>(std::make_shared<Handle::Cylindrical>(
        SimpleFluid::Vec3D<SimpleFluid::ArrReal>{{{inner, outer}, std::move(theta), {0.0, 1.0}}}));
}

void expect_polygon_report(const SimpleFluid::MeshToMeshConservationReport& report, double source, double transferred,
    std::size_t component = 0)
{
    ASSERT_GT(report.source_integral.size(), component);
    ASSERT_GT(report.transferred_integral.size(), component);
    ASSERT_GT(report.target_integral.size(), component);
    ASSERT_GT(report.uncovered_source_integral.size(), component);
    ASSERT_GT(report.transfer_error.size(), component);
    ASSERT_GT(report.conservation_error.size(), component);
    const double tolerance = 3.0e-12 * std::max(1.0, std::abs(source));
    EXPECT_NEAR(report.source_integral[component], source, tolerance);
    EXPECT_NEAR(report.transferred_integral[component], transferred, tolerance);
    EXPECT_NEAR(report.target_integral[component], transferred, tolerance);
    EXPECT_NEAR(report.uncovered_source_integral[component], source - transferred, tolerance);
    EXPECT_NEAR(report.transfer_error[component], 0.0, tolerance);
    EXPECT_NEAR(report.conservation_error[component], 0.0, tolerance);
}
} // namespace

TEST(MeshToMeshTransferPolygonTest, TriangleQuarterRingUsesExactAreasInBothDirections)
{
    const double overlap = 3.0 * std::numbers::pi / 16.0;
    for (const bool composite : {false, true})
    {
        SCOPED_TRACE(composite);
        auto polygon = polygon_mesh({{0, 0, 0}, {2, 0, 0}, {0, 2, 0}}, {{0, 1, 2}}, composite);
        auto annulus = quarter_annulus();
        for (const bool reverse : {false, true})
        {
            SCOPED_TRACE(reverse);
            auto source_mesh = reverse ? polygon : annulus;
            auto target_mesh = reverse ? annulus : polygon;
            const double source_volume = reverse ? 2.0 : overlap;
            const double target_volume = reverse ? overlap : 2.0;
            auto full = partial_polygon_options();
            full.coverage_mode = SimpleFluid::MeshToMeshCoverageMode::RequireFull;
            EXPECT_THROW((Transfer(source_mesh, target_mesh, full)), std::invalid_argument);
            Transfer transfer(source_mesh, target_mesh, partial_polygon_options());
            const auto& coverage = transfer.coverage();
            EXPECT_NEAR(coverage.source_volume, source_volume, 1.0e-13);
            EXPECT_NEAR(coverage.target_volume, target_volume, 1.0e-13);
            EXPECT_NEAR(coverage.overlap_volume, overlap, 1.0e-13);
            EXPECT_NEAR(coverage.uncovered_source_volume, source_volume - overlap, 1.0e-13);
            EXPECT_NEAR(coverage.uncovered_target_volume, target_volume - overlap, 1.0e-13);

            ScalarField source(source_mesh, "source"), target(target_mesh, "target");
            source.put_scalar(4.0);
            const auto intensive = transfer.project(source, target, Quantity::Intensive);
            EXPECT_NEAR(target.value(0), 4.0 * overlap / target_volume, 1.0e-13);
            expect_polygon_report(intensive, 4.0 * source_volume, 4.0 * overlap);

            source.put_scalar(8.0);
            const auto extensive = transfer.project(source, target, Quantity::Extensive);
            EXPECT_NEAR(target.value(0), 8.0 * overlap / source_volume, 1.0e-13);
            expect_polygon_report(extensive, 8.0, 8.0 * overlap / source_volume);
            // Partial projection must not silently become normalized apply().
            EXPECT_THROW(transfer.apply(source, target), std::invalid_argument);
        }
    }
}

TEST(MeshToMeshTransferPolygonTest, QuadrilateralCircleCutRetainsCurvedSegment)
{
    // Quarter unit disk with x >= 1/2: integral sqrt(1-x*x) dx, x in [1/2,1].
    // The inner radius 1/10 does not intersect this quadrilateral.
    const double overlap = std::numbers::pi / 6.0 - std::sqrt(3.0) / 8.0;
    auto polygon = polygon_mesh({{0.5, 0, 0}, {1.5, 0, 0}, {1.5, 1.5, 0}, {0.5, 1.5, 0}}, {{0, 1, 2, 3}});
    auto annulus = quarter_annulus(0.1, 1.0);
    for (const bool reverse : {false, true})
    {
        SCOPED_TRACE(reverse);
        auto source = reverse ? polygon : annulus;
        auto target = reverse ? annulus : polygon;
        Transfer transfer(source, target, partial_polygon_options());
        EXPECT_NEAR(transfer.coverage().overlap_volume, overlap, 2.0e-13);
        ScalarField density(source, "density"), result(target, "result");
        density.put_scalar(1.0);
        const auto report = transfer.project(density, result, Quantity::Intensive);
        EXPECT_NEAR(result.value(0), overlap / target->cell_volume(0), 2.0e-13);
        expect_polygon_report(report, source->cell_volume(0), overlap);
    }
}

TEST(MeshToMeshTransferPolygonTest, DiagonalTriangleCircleCutAndSplitPairHaveExactCoverage)
{
    constexpr double side = 1.25, inner = 0.25;
    const double distance = side / std::sqrt(2.0);
    const double quarter_ring = std::numbers::pi * (1.0 - inner * inner) / 4.0;
    // The omitted circular cap lies entirely in the first quadrant and
    // outside the inner circle. This analytic oracle uses no mesh clipping.
    const double overlap = quarter_ring - std::acos(distance) + distance * std::sqrt(1.0 - distance * distance);
    for (const bool composite : {false, true})
    {
        auto triangle = polygon_mesh({{0, 0, 0}, {side, 0, 0}, {0, side, 0}}, {{0, 1, 2}}, composite);
        auto annulus = quarter_annulus(inner);
        for (const bool reverse : {false, true})
        {
            auto source = reverse ? triangle : annulus;
            auto target = reverse ? annulus : triangle;
            Transfer transfer(source, target, partial_polygon_options());
            EXPECT_NEAR(transfer.coverage().overlap_volume, overlap, 2e-13);
            ScalarField density(source, "density"), result(target, "result");
            density.put_scalar(1.0);
            expect_polygon_report(
                transfer.project(density, result, Quantity::Intensive), source->cell_volume(0), overlap);
        }
        auto pair =
            polygon_mesh({{0, 0, 0}, {side, 0, 0}, {side, side, 0}, {0, side, 0}}, {{0, 1, 3}, {1, 2, 3}}, composite);
        auto sectors = quarter_annulus(inner, 1.0, true);
        Transfer transfer(pair, sectors, partial_polygon_options());
        ScalarField density(pair, "pair_density"), result(sectors, "sector_density");
        density.put_scalar(1.0);
        expect_polygon_report(transfer.project(density, result, Quantity::Intensive), side * side, quarter_ring);
        for (size_t row = 0; row < sectors->num_owned_cells(); ++row)
            EXPECT_NEAR(result.value(static_cast<LO>(row)), 1.0, 2e-13);
    }
}

TEST(MeshToMeshTransferPolygonTest, SignedMulticomponentInventoriesUseSameExactOverlap)
{
    const double overlap = 3.0 * std::numbers::pi / 16.0;
    const std::array<double, 3> values{2.0, -3.0, 0.25};
    auto polygon = polygon_mesh({{0, 0, 0}, {2, 0, 0}, {0, 2, 0}}, {{0, 1, 2}});
    auto annulus = quarter_annulus();
    for (const bool reverse : {false, true})
    {
        auto source_mesh = reverse ? polygon : annulus;
        auto target_mesh = reverse ? annulus : polygon;
        Transfer transfer(source_mesh, target_mesh, partial_polygon_options());
        Pack::multi_vector_type source(source_mesh->owned_cell_map(), values.size());
        Pack::multi_vector_type target(target_mesh->owned_cell_map(), values.size());
        {
            auto view = source.getLocalViewHost(Tpetra::Access::OverwriteAll);
            for (std::size_t j = 0; j < values.size(); ++j)
                view(0, j) = values[j];
        }
        for (const auto quantity : {Quantity::Intensive, Quantity::Extensive})
        {
            const auto report = transfer.project(source, target, quantity);
            const auto view = target.getLocalViewHost(Tpetra::Access::ReadOnly);
            for (std::size_t j = 0; j < values.size(); ++j)
            {
                const double density =
                    values[j] / (quantity == Quantity::Extensive ? source_mesh->cell_volume(0) : 1.0);
                EXPECT_NEAR(view(0, j),
                    density * overlap / (quantity == Quantity::Intensive ? target_mesh->cell_volume(0) : 1.0), 2.0e-13);
                expect_polygon_report(report, density * source_mesh->cell_volume(0), density * overlap, j);
            }
        }
    }
}

TEST(MeshToMeshTransferPolygonTest, ReorderedGeometryIdsKeepTrianglesOnCorrectAngularSides)
{
    using Factory = SimpleFluid::MeshReorderingFactory<Pack>;
    auto polygon = polygon_mesh({{0.5, 0.5, 0}, {1.5, 0.5, 0}, {1.5, 1.5, 0}, {0.5, 1.5, 0}}, {{0, 1, 2}, {0, 2, 3}});
    auto annulus = quarter_annulus(0.1, 3.0, true);
    auto selected = [](Pack::global_ordinal_type gid, const Handle::Vec3&) { return gid == 1; };
    // Compact composite meshes deliberately reject arbitrary reordering.
    // Exercise geometry-ID remapping through the supported direct extrusion.
    auto composite =
        polygon_mesh({{0.5, 0.5, 0}, {1.5, 0.5, 0}, {1.5, 1.5, 0}, {0.5, 1.5, 0}}, {{0, 1, 2}, {0, 2, 3}}, true);
    EXPECT_THROW((void) Factory::selected_cells_first(std::move(composite), selected), std::invalid_argument);
    const auto source_layout = Factory::selected_cells_first(std::move(polygon), selected);
    const auto target_layout = Factory::selected_cells_first(std::move(annulus), selected);
    ASSERT_TRUE(source_layout.mesh->has_reordered_cells());
    ASSERT_TRUE(target_layout.mesh->has_reordered_cells());
    ScalarField source(source_layout.mesh, "source"), target(target_layout.mesh, "target");
    for (std::size_t c = 0; c < source.num_owned_cells(); ++c)
    {
        const auto lid = static_cast<LO>(c);
        source.set_owned_value(lid, source.mesh().cell_geometry_global_id(lid) == 0 ? 2.0 : 6.0);
    }
    Transfer transfer(source_layout.mesh, target_layout.mesh, partial_polygon_options());
    const auto report = transfer.project(source, target, Quantity::Intensive);
    expect_polygon_report(report, 4.0, 4.0);
    for (std::size_t c = 0; c < target.num_owned_cells(); ++c)
    {
        const auto lid = static_cast<LO>(c);
        const double inventory = target.mesh().cell_geometry_global_id(lid) == 0 ? 1.0 : 3.0;
        EXPECT_NEAR(target.value(lid), inventory / target.mesh().cell_volume(lid), 2.0e-13);
    }
}

TEST(MeshToMeshTransferPolygonTest, CurvedCompositeHexahedraAreNotPolygonalPrisms)
{
    auto native = std::make_shared<Handle::Cylindrical>(
        SimpleFluid::Vec3D<SimpleFluid::ArrReal>{{{0.5, 1.0}, {0.0, std::numbers::pi / 2.0}, {0.0, 1.0}}});
    auto composite = std::make_shared<Handle::MultiRegion>(
        std::vector<Handle::MultiRegion::Region>{Meshes::native_region("curved", native)},
        std::vector<Handle::MultiRegion::Interface>{});
    auto curved = std::make_shared<Handle>(composite);
    auto annulus = quarter_annulus();
    ASSERT_EQ(composite->cell_type(0), SimpleFluid::MeshUtils::CellType::HEXAHEDRON);
    EXPECT_THROW((Transfer(curved, annulus, partial_polygon_options())), std::invalid_argument);
    EXPECT_THROW((Transfer(annulus, curved, partial_polygon_options())), std::invalid_argument);
}

TEST(MeshToMeshTransferPolygonTest, TangentMidpointHasZeroOverlap)
{
    auto polygon = polygon_mesh({{-1, 1, 0}, {1, 1, 0}, {1, 2, 0}, {-1, 2, 0}}, {{0, 1, 2, 3}});
    auto annulus = std::make_shared<Handle>(std::make_shared<Handle::Cylindrical>(
        SimpleFluid::Vec3D<SimpleFluid::ArrReal>{{{0.1, 1}, {0, std::numbers::pi}, {0, 1}}}));
    for (const bool reverse : {false, true})
    {
        auto source = reverse ? polygon : annulus;
        auto target = reverse ? annulus : polygon;
        Transfer transfer(source, target, partial_polygon_options());
        EXPECT_NEAR(transfer.coverage().overlap_volume, 0, 1e-14);
        ScalarField density(source, "density"), result(target, "result");
        density.put_scalar(2);
        const auto report = transfer.project(density, result, Quantity::Intensive);
        expect_polygon_report(report, 2 * source->cell_volume(0), 0);
    }
}

TEST(MeshToMeshTransferPolygonTest, AnnularTangentPrismsConserveEachLayerInBothDirections)
{
    // Run 39, 10 mm target rows 13508, 13526, 13532 and 44 mm source row 310.
    // In the corresponding half-turn frame the last-to-first edge has a
    // nonpositive bore discriminant but its midpoint rounds one ulp inside.
    constexpr double bore = 0.03815, pi = std::numbers::pi;
    const SimpleFluid::ArrReal fluid_z{0.11641406250000001, 0.12251757812500001, 0.13014697265625};
    const auto check = [&](const SimpleFluid::Arr<Handle::Vec3>& points, const SimpleFluid::ArrReal& z)
    {
        SCOPED_TRACE(points.front().x);
        auto prism = polygon_mesh(points, {{0, 1, 2, 3}}, true, z);
        for (const bool inside_bore : {false, true})
        {
            SCOPED_TRACE(inside_bore);
            auto radii = inside_bore ? SimpleFluid::ArrReal{0.01, bore} : SimpleFluid::ArrReal{bore, 0.039, 0.1};
            auto sectors = std::make_shared<Handle>(std::make_shared<Handle::Cylindrical>(
                SimpleFluid::Vec3D<SimpleFluid::ArrReal>{{radii, {0., pi, 2 * pi}, {z.front(), z.back()}}}));
            for (const bool reverse : {false, true})
            {
                SCOPED_TRACE(reverse);
                auto source = reverse ? prism : sectors;
                auto target = reverse ? sectors : prism;
                Transfer transfer(source, target, partial_polygon_options());
                const auto& coverage = transfer.coverage();
                const auto& covered = reverse ? coverage.source_covered_volumes : coverage.target_covered_volumes;
                ASSERT_EQ(covered.size(), 2u);
                double volume = 0.;
                for (LO layer = 0; layer < 2; ++layer)
                {
                    const double native = prism->cell_volume(layer);
                    EXPECT_NEAR(covered[layer], inside_bore ? 0. : native, 2e-12 * native);
                    volume += native;
                }
                ScalarField density(source, "density"), result(target, "result");
                density.put_scalar(1.);
                const auto report = transfer.project(density, result, Quantity::Intensive);
                EXPECT_NEAR(report.target_integral[0], inside_bore ? 0. : volume, 2e-12 * volume);
                EXPECT_NEAR(report.transfer_error[0], 0., 2e-12 * volume);
            }
        }
    };
    check({{0.00716273116522968, 0.03754835171029466, 0}, {0.007538234764979598, 0.03951681051555257, 0},
              {0.002526023890234044, 0.040150000000000005, 0}, {0.002400194555726744, 0.03815, 0}},
        fluid_z);
    check({{-0.03349719891402297, -0.018415240938410737, 0}, {-0.03525327749405038, -0.019380653307396883, 0},
              {-0.03254625492376144, -0.023646238329416532, 0}, {-0.030925021801780795, -0.022468343518486693, 0}},
        fluid_z);
    check({{-0.011812307225448751, -0.0363545434838199, 0}, {-0.012431563174358253, -0.03826041732307651, 0},
              {-0.007538234764979593, -0.03951681051555257, 0}, {-0.007162731165229676, -0.037548351710294664, 0}},
        fluid_z);
    check({{-0.02933622871208811, -0.024616018692445462, 0}, {-0.0698799492290022, -0.0586362396247428, 0},
              {-0.05863623962474282, -0.06987994922900219, 0}, {-0.024616018692445472, -0.029336228712088106, 0}},
        {0., 0.025, 0.05});
}

TEST(MeshToMeshTransferPolygonTest, RoundedTangentRetainsTheOuterArcAndInnerLune)
{
    using namespace SimpleFluid::mesh_transfer_detail;
    // The base is tangent at (0.246, 0.328) with half-length 0.2132.
    // Its represented midpoint rounds inside the disk even without FMA.
    const std::array<PolygonPoint, 3> triangle{{{0., 0.}, {0.41656, 0.20008}, {0.07543999999999997, 0.45592}}};
    constexpr double r = 0.41, turn = 2 * std::numbers::pi;
    const double sector = r * r * std::atan(0.2132 / r);
    const double lune = r * 0.2132 - sector;
    EXPECT_NEAR(polygon_sector_area(triangle, 0., r, 0., turn), sector, 2e-14 * sector);
    EXPECT_NEAR(polygon_sector_area(triangle, r, 1., 0., turn), lune, 2e-14 * lune);
}

TEST(MeshToMeshTransferPolygonTest, TangentSquareRetainsAreaAcrossDiscriminantRange)
{
    using namespace SimpleFluid::mesh_transfer_detail;
    for (const double s : {0x1p-300, 1., 0x1p300})
    {
        SCOPED_TRACE(s);
        const std::array<PolygonPoint, 4> square{{{-s, -s}, {s, -s}, {s, s}, {-s, s}}};
        const double corners = (4. - std::numbers::pi) * s * s;
        EXPECT_NEAR(polygon_sector_area(square, s, 2 * s, 0., 2 * std::numbers::pi), corners, 2e-14 * corners);
    }
}

TEST(MeshToMeshTransferPolygonTest, DistinctCrossingsSurviveIdenticalRoundedEdgeParameters)
{
    using namespace SimpleFluid::mesh_transfer_detail;
    // Both outer roots round to t=1/2 on the long edge. The inner
    // circle is tangent, leaving the entire 120-degree cap.
    constexpr double r = 0x1p-60, y = r / 2, turn = 2 * std::numbers::pi;
    const double cap = r * r * (std::numbers::pi / 3 - std::sqrt(3.) / 4);
    const auto area = [&](double left, double right)
    {
        const std::array<PolygonPoint, 4> box{{{left, y}, {right, y}, {right, 2.}, {left, 2.}}};
        return polygon_sector_area(box, y, r, 0., turn);
    };
    EXPECT_NEAR(area(-2., 2.), cap, 2e-14 * cap);
    // Splitting off-center also puts one cut very close to an endpoint.
    for (const double split : {-r / 4, r / 4})
        EXPECT_NEAR(area(-2., split) + area(split, 2.), cap, 2e-14 * cap);
}

TEST(MeshToMeshTransferPolygonTest, NearTangentCapsConvergeFromBothSidesOfTheCircle)
{
    using namespace SimpleFluid::mesh_transfer_detail;
    constexpr double turn = 2 * std::numbers::pi;
    double previous = 0.;
    for (const double penetration : {1e-12, 1e-11, 1e-10, 1e-9, 1e-8, 1e-7, 1e-6})
    {
        SCOPED_TRACE(penetration);
        const double y = 1. - penetration, h = 1. - y;
        const double w = 2 * std::sqrt(2 * h);
        const std::array<PolygonPoint, 4> box{{{-w, y}, {w, y}, {w, 1. + h}, {-w, 1. + h}}};
        // Integrate 2 sqrt(2u-u^2) from 0 to h. The series avoids subtracting
        // nearly equal sector and triangle areas at very small cap heights.
        const double cap = (4. / 3.) * h * std::sqrt(2 * h) * (1. - 3. * h / 20. - 3. * h * h / 224.);
        const double rectangle = 2 * w * ((1. + h) - y);
        const double disk = polygon_sector_area(box, 0., 1., 0., turn);
        const double annulus = polygon_sector_area(box, 1., 2., 0., turn);
        const double roundoff = 16 * std::numeric_limits<double>::epsilon() * w;
        EXPECT_GT(disk, previous);
        EXPECT_NEAR(disk, cap, roundoff);
        EXPECT_NEAR(annulus, rectangle - cap, roundoff);
        EXPECT_NEAR(disk + annulus, rectangle, roundoff);
        previous = disk;
    }
}

TEST(MeshToMeshTransferPolygonTest, RepeatedCoordinateWindingIsRejected)
{
    auto annulus = quarter_annulus();
    EXPECT_THROW((
                     [&]
                     {
                         // Distinct node IDs tracing the same triangle twice must not create
                         // twice the physical overlap simply because its native area is doubled.
                         auto polygon = polygon_mesh(
                             {{0, 0, 0}, {2, 0, 0}, {0, 2, 0}, {0, 0, 0}, {2, 0, 0}, {0, 2, 0}}, {{0, 1, 2, 3, 4, 5}});
                         Transfer transfer(polygon, annulus, partial_polygon_options());
                     }()),
        std::invalid_argument);
}
