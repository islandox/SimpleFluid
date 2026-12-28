/** Independent fixed-grid oracles for heterogeneous EQMOM transport. */
#include "MoM/quadratures/EqmomBetaReduction.hh"
#include "solvers/details/LowMachEqmomTransport.hh"
#include "solvers/unitTests/EqmomNativeBeta1Fixtures.hh"
#include "solvers/unitTests/EqmomV3HandoffFixtures.hh"
#include "utils/CompensatedSum.hh"
#include "utils/testing_environment.hh"

#include <Teuchos_CommHelpers.hpp>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cfenv>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <limits>
#include <numbers>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace SimpleFluid::Reacting::eqmom_transport_detail
{
namespace
{
const auto environment = ::testing::AddGlobalTestEnvironment(new utils_test::KokkosEnvironment);
using Sum = detail::CompensatedSum<double>;

constexpr double pressure = 8., reference_temperature = 2., reference_energy = -.125;
constexpr double epsilon = std::numeric_limits<double>::epsilon();
constexpr double inf = std::numeric_limits<double>::infinity();

EqmomSegmentSpec beta(double lo, double hi, std::uint32_t nodes = 1, std::uint32_t order = 4)
{
    return {lo, hi, EqmomKernelKind::Beta, nodes, order, 1};
}

EqmomSegmentSpec tail(double lo, std::uint32_t nodes = 2, std::uint32_t order = 5)
{
    return {lo, inf, EqmomKernelKind::ShiftedGamma, nodes, order, 2};
}

std::shared_ptr<Mesh> cartesian(ArrReal x, ArrReal y = {0., 1.})
{
    const int ranks = Tpetra::getDefaultComm()->getSize();
    return std::make_shared<Mesh>(
        std::make_shared<Mesh::Cartesian>(Vec3D<ArrReal>{std::move(x), std::move(y), {0., 1.}}),
        Mesh::DistributionOptions{.allow_empty_partitions = true,
            .orthogonal_partitions = std::array<std::size_t, 3>{static_cast<std::size_t>(ranks), 1, 1}});
}

template<class T> T reduce(const Mesh& mesh, Teuchos::EReductionType op, T local)
{
    T global{};
    Teuchos::reduceAll(*mesh.owned_cell_map()->getComm(), op, 1, &local, &global);
    return global;
}

void check_ownership(const Mesh& mesh, int cells, int x_columns)
{
    const int ranks = mesh.owned_cell_map()->getComm()->getSize();
    if (const char* required = std::getenv("SIMPLEFLUID_EQMOM_TRANSPORT_EXPECTED_RANKS"))
        EXPECT_EQ(ranks, std::stoi(required));
    else
        EXPECT_EQ(ranks, 1);
    const int empty = reduce(mesh, Teuchos::REDUCE_SUM, static_cast<int>(mesh.num_owned_cells() == 0));
    EXPECT_EQ(reduce(mesh, Teuchos::REDUCE_SUM, static_cast<int>(mesh.num_owned_cells())), cells);
    EXPECT_EQ(empty, std::max(0, ranks - x_columns));
    int partitions = 0;
    for (std::size_t f = 0; f < mesh.num_owned_faces(); ++f)
    {
        const LO face = static_cast<LO>(f);
        if (mesh.is_interior_face(face) &&
            (!mesh.is_owned_cell(mesh.owner_cell(face)) || !mesh.is_owned_cell(mesh.neighbor_cell(face))))
            ++partitions;
    }
    partitions = reduce(mesh, Teuchos::REDUCE_SUM, partitions);
    if (ranks > 1 && x_columns > 1)
        EXPECT_GT(partitions, 0);
    testing::Test::RecordProperty("actual_mpi_ranks", ranks);
    testing::Test::RecordProperty("empty_owners", empty);
    testing::Test::RecordProperty("partition_faces", partitions);
}

enum class Method
{
    Implicit,
    Kinetic,
    Linear
};
constexpr std::array methods{Method::Implicit, Method::Kinetic, Method::Linear};

struct Problem
{
    std::shared_ptr<Mesh> mesh;
    Face carrier;
    EqmomTransportFieldState fields;

    Problem(std::shared_ptr<Mesh> mesh_, std::vector<EqmomSegmentSpec> specs, bool nonlinear = false,
        EqmomClosureVersions versions = {}, double mass_scale = 1.)
        : mesh(std::move(mesh_)), carrier(mesh, 0., "eqmom_test_oriented_carrier_flux")
    {
        const auto catalog = std::make_shared<const SpeciesCatalog>(
            std::vector<SpeciesDefinition>{{47, "test gas", 1., {{"G", 1}}, {SpeciesPhase::Dispersed}}});
        const auto lower = specs.front().lower_mass_kg > 0 ? EqmomLowerBoundaryPolicy::ClosedPhysicalMinimum
                                                           : EqmomLowerBoundaryPolicy::OpenZero;
        const auto upper = std::isfinite(specs.back().upper_mass_kg) ? EqmomUpperBoundaryPolicy::FiniteOutletRequired
                                                                     : EqmomUpperBoundaryPolicy::Unbounded;
        fields.schema = std::make_shared<const EqmomPopulationSchema>(catalog, catalog->fingerprint(),
            "test EQMOM family", Flow::PhaseRoleDescriptor{Flow::PhaseRole::DispersedGas, "test EQMOM family"},
            mass_scale, std::vector<EqmomMassFraction>{{47, 1.}}, std::move(specs), lower, upper, versions);
        constexpr ThermodynamicBounds bounds{.5, 8., 4., 16.};
        if (nonlinear)
        {
            // Ideal pressure/density with a positive variable Cv. Its volume at
            // fixed pressure is a concave function of specific internal energy.
            fields.gas = std::make_shared<const MixtureThermodynamics>(catalog, bounds, EOSKind::Gas,
                [](double t, double p, std::span<const double>)
                {
                    const double e = std::fma(t, t, -4.);
                    return MixtureThermodynamicPoint{p / t, e, e + t, 2. * t, 0., -p / (t * t), 1. / t, {p}};
                });
        }
        else
            fields.gas = make_ideal_gas_mixture(catalog, {{2., reference_temperature, reference_energy}}, bounds,
                EnergyConvention::IncludesFormationEnergy, 1.);
        fields.cells.resize(mesh->num_owned_cells());
    }

    EqmomExpandedMoments blank() const { return {std::vector<double>(fields.schema->total_moment_width())}; }

    void uniform(EqmomExpandedMoments& moments, std::size_t segment, double count) const
    {
        auto block = moments.segment(*fields.schema, segment);
        for (std::size_t k = 0; k < block.size(); ++k)
            block[k] = count / static_cast<double>(k + 1);
    }

    void atom(EqmomExpandedMoments& moments, std::size_t segment, double count, double local) const
    {
        for (double& value : moments.segment(*fields.schema, segment))
        {
            value += count;
            count *= local;
        }
    }

    void set(std::size_t c, const EqmomExpandedMoments& moments, double temperature = reference_temperature,
        std::optional<double> energy_per_mass = {}, Vector carrier_velocity = {})
    {
        Sum count, mass;
        for (std::size_t r = 0; r < fields.schema->segments().size(); ++r)
        {
            const auto block = moments.segment(*fields.schema, r);
            count += block[0];
            const auto& spec = fields.schema->segments()[r];
            const double width = fields.schema->segment_physical_scale_kg(r);
            if (spec.coordinate == EqmomCoordinateKind::PhysicalMass)
                mass += std::fma(width, block[1], spec.lower_mass_kg * block[0]);
            else
                mass += native_beta1_test::mass(*fields.schema, r, block);
        }
        auto& cell = fields.cells.at(c);
        cell.number = count.value();
        cell.species_moles = {mass.value()};
        cell.internal_energy_J = mass.value() * energy_per_mass.value_or(std::fma(
                                                    2., temperature - reference_temperature, reference_energy));
        cell.advected_material_volume_m3 = mass.value() * temperature / pressure;
        cell.temperature_seed_K = cell.number > 0 ? temperature : 0.;
        cell.carrier_pressure_pa = pressure;
        cell.velocity = carrier_velocity;
        cell.shape = eqmom_pack_moments(*fields.schema, cell.number, cell.species_moles, moments);
    }

    EqmomTransportResult advance(
        Method method, double dt, EqmomKineticOptions kinetic = {}, EqmomLinearOptions linear = {})
    {
        carrier.sync_ghosts();
        switch (method)
        {
            case Method::Implicit:
                return transport_eqmom_implicit(*mesh, carrier, fields, dt);
            case Method::Kinetic:
                return transport_eqmom_kinetic(*mesh, carrier, fields, dt, kinetic);
            case Method::Linear:
                return transport_eqmom_linear(*mesh, carrier, fields, dt, linear);
        }
        throw std::logic_error("Unknown fixture method.");
    }

    void flux_between(LO face, double positive, const std::function<bool(const Vector&)>& donor)
    {
        if (!mesh->is_interior_face(face))
            return;
        const bool from_owner = donor(mesh->cell_centroid(mesh->owner_cell(face)));
        const bool from_neighbor = donor(mesh->cell_centroid(mesh->neighbor_cell(face)));
        if (from_owner != from_neighbor)
            carrier.set_owned_value(face, from_owner ? positive : -positive);
    }
};

std::vector<double> totals(const Mesh& mesh, const EqmomTransportFieldState& fields)
{
    const EqmomExpandedLayout layout(*fields.schema);
    std::vector<Sum> sums(layout.total_channels + 1);
    for (const auto& cell : fields.cells)
    {
        const auto block = expand_eqmom_cell(fields, cell);
        for (std::size_t q = 0; q < block.size(); ++q)
            sums[q] += block[q];
        sums.back() += cell.advected_material_volume_m3;
    }
    std::vector<double> local(sums.size()), global(sums.size());
    std::ranges::transform(sums, local.begin(), [](const Sum& s) { return s.value(); });
    Teuchos::reduceAll(*mesh.owned_cell_map()->getComm(), Teuchos::REDUCE_SUM, checked_eqmom_count(sums.size()),
        local.data(), global.data());
    return global;
}

void check_block(
    std::span<const double> actual, std::span<const double> expected, double scale, double tolerance = 4096 * epsilon)
{
    ASSERT_EQ(actual.size(), expected.size());
    for (std::size_t q = 0; q < expected.size(); ++q)
    {
        SCOPED_TRACE(q);
        EXPECT_NEAR(actual[q], expected[q], tolerance * std::max(std::abs(expected[q]), scale));
    }
}

void check_conservation(const Problem& problem, const EqmomTransportResult& result)
{
    const auto before = totals(*problem.mesh, problem.fields);
    const auto after = totals(*problem.mesh, result.state);
    check_block(after, before, std::abs(before[0]), 3e-12);
}

TEST(LowMachEqmomTransportTest, NativeBeta1ChainMixesCurvatureAndConservesEveryChannel)
{
    namespace B = native_beta1_test;
    constexpr double count = 1e11, duration = .25, rate = .125;
    for (const auto method : methods)
    {
        SCOPED_TRACE(static_cast<int>(method));
        Problem problem(cartesian({0., 1., 2.}), B::segments(), false, B::versions, B::reference_mass);
        const auto& schema = *problem.fields.schema;
        ASSERT_EQ(schema.total_moment_width(), 14u);
        check_ownership(*problem.mesh, 2, 2);
        for (std::size_t c = 0; c < problem.fields.cells.size(); ++c)
        {
            const bool right = problem.mesh->cell_centroid(static_cast<LO>(c)).x > 1.;
            problem.set(c, B::moments(schema, count, right));
        }
        if (method != Method::Kinetic)
            for (const auto face : problem.carrier.owned_face_ids())
                problem.flux_between(face, rate, [](const Vector& point) { return point.x < 1.; });
        EqmomKineticOptions kinetic;
        kinetic.slip = [](const EqmomTransportSample& sample, const EqmomFamilyCellState&)
        { return Vector{rate * (1. + sample.point.local_coordinate), 0., 0.}; };
        kinetic.beta_reduction = EqmomBetaReductionPolicy::qualification();
        const auto result = problem.advance(method, duration, kinetic);
        check_conservation(problem, result);
        for (const auto& defect : result.local_reduction_changes)
            EXPECT_EQ(defect.value(), 0.);

        const EqmomExpandedLayout layout(schema);
        const double implicit_fraction = duration * rate / (1. + duration * rate);
        const auto oracle = method == Method::Implicit
                                ? B::moments(schema, count * implicit_fraction)
                                : B::moments(schema, count, false, rate * duration, rate * duration);
        std::vector<double> local_transfer(schema.total_moment_width()), transfer(local_transfer.size());
        for (const auto face : problem.carrier.owned_face_ids())
        {
            if (!problem.mesh->is_interior_face(face))
                continue;
            const auto& receipt = result.owned_faces[problem.carrier.owned_row(face)];
            const bool forward = problem.mesh->face_area_vector(face).x > 0.;
            const auto& moved = forward ? receipt.forward : receipt.backward;
            const auto& reverse = forward ? receipt.backward : receipt.forward;
            EXPECT_EQ(reverse.mass_kg, 0.);
            double moved_kg = 0.;
            for (std::size_t r = 0; r < schema.segments().size(); ++r)
            {
                const auto start = schema.moment_offset(r);
                for (std::size_t k = 0; k < schema.moment_width(r); ++k)
                    local_transfer[start + k] = moved.channels[layout.moment(r, k)];
                moved_kg +=
                    B::mass(schema, r, std::span<const double>(local_transfer).subspan(start, schema.moment_width(r)));
            }
            EXPECT_NEAR(moved.mass_kg, moved_kg, 4096 * epsilon * moved_kg);
            EXPECT_NEAR(moved.channels.front(), moved_kg, 4096 * epsilon * moved_kg);
            if (method != Method::Linear)
                for (std::size_t k = 0; k < local_transfer.size(); ++k)
                    EXPECT_NEAR(local_transfer[k], oracle.moments[k], 4096 * epsilon * oracle.moments[k]);
        }
        Teuchos::reduceAll(*problem.mesh->owned_cell_map()->getComm(), Teuchos::REDUCE_SUM,
            checked_eqmom_count(transfer.size()), local_transfer.data(), transfer.data());
        for (std::size_t r = 0; r < 3; ++r)
            EXPECT_GT(transfer[schema.moment_offset(r) + 2], 0.);
        for (std::size_t c = 0; c < result.state.cells.size(); ++c)
        {
            const bool right = problem.mesh->cell_centroid(static_cast<LO>(c)).x > 1.;
            auto expected = B::moments(schema, count, right);
            for (std::size_t k = 0; k < transfer.size(); ++k)
                expected.moments[k] += right ? transfer[k] : -transfer[k];
            const auto& cell = result.state.cells[c];
            const auto actual = eqmom_unpack_moments(schema, cell.number, cell.species_moles, cell.shape);
            for (std::size_t k = 0; k < expected.moments.size(); ++k)
                EXPECT_NEAR(actual.moments[k], expected.moments[k], 4096 * epsilon * expected.moments[k]);
        }
    }
}

TEST(LowMachEqmomTransportTest, KineticCommitAuditsOptInReductionOfAnUnresolvedBetaMixture)
{
    auto segment = beta(1.8185412232057999e-22, 4.38038928024053e-14, 2, 4);
    segment.coordinate = EqmomCoordinateKind::CubeRootPhysicalMass;
    Problem problem(cartesian({0., 1., 2.}), {segment}, false, eqmom_test::centered_versions);
    check_ownership(*problem.mesh, 2, 2);

    // Separate the two analytic components of the recorded annular mixture.
    // Advect half the right stock into the left cell at a common node speed.
    constexpr double width = 2.0259606598918381e-5;
    constexpr std::array count{32961961874012.293, 2 * 49337418390.339386};
    constexpr std::array mean{.0020669115882407778, .0020871425432731165};
    for (std::size_t c = 0; c < problem.fields.cells.size(); ++c)
    {
        const std::size_t side = problem.mesh->cell_centroid(static_cast<LO>(c)).x > 1. ? 1 : 0;
        auto moments = problem.blank();
        double order = count[side];
        for (std::size_t k = 0; k < moments.moments.size(); ++k)
        {
            moments.moments[k] = order;
            order *= std::fma(static_cast<double>(k), width, mean[side]) / std::fma(static_cast<double>(k), width, 1.);
        }
        problem.set(c, moments, reference_temperature, {}, {static_cast<double>(side), 0., 0.});
    }

    const auto stock_before = problem.fields.cells;
    EqmomKineticOptions kinetic;
    kinetic.slip = [](const EqmomTransportSample&, const EqmomFamilyCellState& cell)
    { return Vector{-.5 * cell.velocity.x, 0., 0.}; };
    EXPECT_THROW((void) problem.advance(Method::Kinetic, 1., kinetic), std::exception);
    for (std::size_t c = 0; c < stock_before.size(); ++c)
    {
        const auto& current = problem.fields.cells[c];
        EXPECT_EQ(current.number, stock_before[c].number);
        EXPECT_EQ(current.species_moles, stock_before[c].species_moles);
        EXPECT_EQ(current.internal_energy_J, stock_before[c].internal_energy_J);
        EXPECT_EQ(current.advected_material_volume_m3, stock_before[c].advected_material_volume_m3);
        EXPECT_EQ(current.shape.extra_scalars, stock_before[c].shape.extra_scalars);
    }

    kinetic.beta_reduction = EqmomBetaReductionPolicy::qualification();
    const auto result = problem.advance(Method::Kinetic, 1., kinetic);
    ASSERT_EQ(result.euler_stages, 1u);
    const EqmomExpandedLayout layout(*result.state.schema);
    const auto before = totals(*problem.mesh, problem.fields);
    const auto after = totals(*problem.mesh, result.state);
    for (std::size_t k : {std::size_t{0}, layout.moment(0, 0), layout.moment(0, 1), layout.internal_energy})
        EXPECT_NEAR(after[k], before[k], 64 * epsilon * std::abs(before[k]));
    const auto volume = [](const auto& state)
    {
        Sum total;
        for (const auto& cell : state.cells)
            total += cell.advected_material_volume_m3;
        return total.value();
    };
    const double old_volume = reduce(*problem.mesh, Teuchos::REDUCE_SUM, volume(problem.fields));
    const double new_volume = reduce(*problem.mesh, Teuchos::REDUCE_SUM, volume(result.state));
    EXPECT_NEAR(new_volume, old_volume, 64 * epsilon * old_volume);
    int reduced_cells = 0;
    for (std::size_t c = 0; c < result.state.cells.size(); ++c)
    {
        if (problem.mesh->cell_centroid(static_cast<LO>(c)).x >= 1.)
            continue;
        const auto& cell = result.state.cells[c];
        EXPECT_NEAR(cell.number, count[0] + .5 * count[1], 64 * epsilon * cell.number);
        const auto canonical = eqmom_unpack_moments(*result.state.schema, cell.number, cell.species_moles, cell.shape);
        const auto inversion = invert_eqmom_moments(*result.state.schema, canonical);
        EXPECT_EQ(inversion.segments.front().status, EqmomInversionStatus::OneKernel);
        EXPECT_TRUE(inversion.valid());
        ++reduced_cells;
    }
    EXPECT_EQ(reduce(*problem.mesh, Teuchos::REDUCE_SUM, reduced_cells), 1);
}

TEST(LowMachEqmomTransportTest, ClosedRecirculationPreservesContinuousAndEndpointSegments)
{
    Problem problem(cartesian({0., 1., 2.}, {0., 1., 2.}), {beta(.5, 1.), beta(1., 2.), tail(2.)});
    check_ownership(*problem.mesh, 4, 2);
    auto moments = problem.blank();
    problem.uniform(moments, 0, .5);
    problem.uniform(moments, 1, .25);
    problem.atom(moments, 2, .25, 0.);
    for (std::size_t c = 0; c < problem.fields.cells.size(); ++c)
        problem.set(c, moments);

    for (const LO face : problem.carrier.owned_face_ids())
    {
        if (!problem.mesh->is_interior_face(face))
            continue;
        const auto center = problem.mesh->face_centroid(face);
        const auto area = problem.mesh->face_area_vector(face);
        const double rate = .25 * (area.x * (center.y < 1. ? 1. : -1.) + area.y * (center.x < 1. ? -1. : 1.));
        problem.carrier.set_owned_value(face, rate);
    }
    for (const auto method : methods)
    {
        SCOPED_TRACE(static_cast<int>(method));
        const auto result = problem.advance(method, .5);
        check_conservation(problem, result);
        ASSERT_EQ(result.state.cells.size(), problem.fields.cells.size());
        for (std::size_t c = 0; c < result.state.cells.size(); ++c)
        {
            const auto& old = problem.fields.cells[c];
            const auto& cell = result.state.cells[c];
            check_block(expand_eqmom_cell(result.state, cell), expand_eqmom_cell(problem.fields, old), old.number);
            EXPECT_NEAR(cell.advected_material_volume_m3, old.advected_material_volume_m3, 5e-13);
            const auto recovered = recover_eqmom_cell(result.state, cell);
            EXPECT_NEAR(recovered.temperature_K, reference_temperature, 5e-13);
            const auto inverted = invert_eqmom_moments(*result.state.schema,
                eqmom_unpack_moments(*result.state.schema, cell.number, cell.species_moles, cell.shape));
            EXPECT_EQ(inverted.segments.at(0).status, EqmomInversionStatus::OneKernel);
            EXPECT_EQ(inverted.segments.at(1).status, EqmomInversionStatus::OneKernel);
            EXPECT_EQ(inverted.segments.at(2).status, EqmomInversionStatus::EndpointDirac);
        }
        if (method == Method::Linear)
            EXPECT_EQ(result.euler_stages, 2u);
        if (method == Method::Implicit)
            EXPECT_LE(result.maximum_stored_matrix_residual, 2e-13);
    }
}

TEST(LowMachEqmomTransportTest, AllSchemesConserveMixedDirectionalPacketsAndEveryLocalOrder)
{
    auto cubic = beta(0., 8., 2, 3);
    cubic.coordinate = EqmomCoordinateKind::CubeRootPhysicalMass;
    Problem problem(cartesian({0., 1., 2.}, {0., 1., 2.}), {cubic, beta(8., 12.)});
    check_ownership(*problem.mesh, 4, 2);
    auto moments = problem.blank();
    problem.uniform(moments, 0, .125);
    problem.uniform(moments, 1, .03125);
    for (std::size_t c = 0; c < problem.fields.cells.size(); ++c)
        problem.set(c, moments);
    for (const LO face : problem.carrier.owned_face_ids())
    {
        if (!problem.mesh->is_interior_face(face))
            continue;
        const auto center = problem.mesh->face_centroid(face);
        const auto area = problem.mesh->face_area_vector(face);
        problem.carrier.set_owned_value(
            face, .25 * (area.x * (center.y < 1. ? 1. : -1.) + area.y * (center.x < 1. ? -1. : 1.)));
    }
    constexpr double dt = .5, family_kg = .125 * 8 / 4 + .03125 * 10;
    const EqmomExpandedLayout layout(*problem.fields.schema);
    ASSERT_EQ(layout.total_moment_width, 8u);
    for (const auto [method, mc] : {std::pair{Method::Implicit, false}, std::pair{Method::Kinetic, false},
             std::pair{Method::Linear, false}, std::pair{Method::Linear, true}})
    {
        SCOPED_TRACE(::testing::Message() << static_cast<int>(method) << ' ' << mc);
        EqmomLinearOptions linear;
        if (mc)
            linear.limiter = EqmomLinearLimiter::TvdMc;
        const auto swept = problem.advance(method, dt, {}, linear);
        check_conservation(problem, swept);
        for (const LO face : problem.carrier.owned_face_ids())
        {
            const double flux = problem.carrier.owned_value(face);
            const auto& receipt = swept.owned_faces[problem.carrier.owned_row(face)];
            for (const bool forward : {true, false})
            {
                const auto& packet = forward ? receipt.forward : receipt.backward;
                const double amount = (forward ? flux > 0 : flux < 0) ? dt * std::abs(flux) : 0;
                const double kg = amount * family_kg;
                EXPECT_NEAR(packet.mass_kg, kg, 4096 * std::numeric_limits<double>::epsilon() * kg);
                EXPECT_NEAR(packet.channels.front(), kg, 4096 * std::numeric_limits<double>::epsilon() * kg);
                for (std::size_t k = 0; k < moments.moments.size(); ++k)
                {
                    const double expected = amount * moments.moments[k];
                    EXPECT_NEAR(packet.channels[layout.species_count + k], expected,
                        4096 * std::numeric_limits<double>::epsilon() * expected);
                }
            }
        }
    }
}

TEST(LowMachEqmomTransportTest, V3TransportsTargetedBirthAndExplicitReductionWithDirectionalBalances)
{
    auto segment = beta(0., 8., 2, 4);
    segment.coordinate = EqmomCoordinateKind::CubeRootPhysicalMass;
    constexpr double dt = .25, rate = .5, cfl = rate * dt;
    for (const bool reduced : {false, true})
    {
        SCOPED_TRACE(reduced);
        Problem f(cartesian({0., 1., 2.}), {segment}, false, eqmom_test::centered_versions);
        check_ownership(*f.mesh, 2, 2);
        const auto& schema = *f.fields.schema;
        EqmomPopulationState stock;
        EqmomExpandedMoments raw;
        std::vector<double> native;
        if (reduced)
        {
            // Exact-rational rising-factorial mixture, rounded once per order.
            // Means .6-(1-w)*2^-6 and .6+w*2^-6, w=2^-10, width=.001.
            const EqmomExpandedMoments original{
                {1., 0x1.3333333333333p-1, 0x1.70e2c10bb4e9dp-2, 0x1.bb40a581911abp-3, 0x1.0a7b7a95f31f2p-3}};
            native = {8 * original.moments[3]};
            const auto proposal = propose_eqmom_mass_preserving_beta1(
                schema, 1., native, original, 0, EqmomBetaReductionPolicy::qualification());
            ASSERT_TRUE(proposal.candidate) << static_cast<int>(proposal.receipt.reason);
            raw = proposal.candidate->expanded;
            stock = {1., proposal.candidate->compact};
            EXPECT_NE(raw.moments[4], original.moments[4]);
        }
        else
        {
            // Uniform local Beta with E[m]=8 E[x^3]=2 kg.
            const auto source =
                eqmom_test::targeted_birth_endpoint(schema, 1., 2., {EqmomBetaBirthWidthBasis::AbsoluteLocal, .5});
            stock = source.population;
            raw = source.moments;
            native = source.species.dispersedPopulations.front().amounts;
            EXPECT_EQ(native, (std::vector<double>{2.}));
            const std::array uniform{1., .5, 1. / 3., .25, .2};
            check_block(raw.moments, uniform, 0.);
        }

        for (const bool reverse : {false, true})
        {
            SCOPED_TRACE(reverse);
            const auto is_donor = [reverse](const Vector& center) { return (center.x < 1.) != reverse; };
            for (std::size_t c = 0; c < f.fields.cells.size(); ++c)
            {
                f.set(c, f.blank());
                if (is_donor(f.mesh->cell_centroid(static_cast<LO>(c))))
                {
                    auto& cell = f.fields.cells[c];
                    cell.number = stock.number;
                    cell.shape = stock.shape;
                    cell.species_moles = native;
                    cell.internal_energy_J = native[0] * reference_energy;
                    cell.advected_material_volume_m3 = native[0] * reference_temperature / pressure;
                    cell.temperature_seed_K = reference_temperature;
                }
            }
            for (const auto face : f.carrier.owned_face_ids())
                f.flux_between(face, rate, is_donor);

            for (const auto [method, mc, moved] :
                {std::tuple{Method::Implicit, false, cfl / (1. + cfl)}, std::tuple{Method::Kinetic, false, cfl},
                    // Realizability-only reconstruction uses the midpoint
                    // trace in both stages, since the two-cell total is fixed.
                    std::tuple{Method::Linear, false, .5 * cfl},
                    // MC pins the trace to the donor-center stock to preserve
                    // the retained donor's density maximum in each stage.
                    std::tuple{Method::Linear, true, cfl * (1. - .5 * cfl)}})
            {
                SCOPED_TRACE(::testing::Message() << static_cast<int>(method) << ' ' << mc);
                EqmomLinearOptions linear;
                if (mc)
                    linear.limiter = EqmomLinearLimiter::TvdMc;
                const auto result = f.advance(method, dt, {}, linear);
                check_conservation(f, result);
                for (const auto face : f.carrier.owned_face_ids())
                {
                    const double flux = f.carrier.owned_value(face);
                    const auto& receipt = result.owned_faces[f.carrier.owned_row(face)];
                    for (const bool forward : {false, true})
                    {
                        const double fraction = (forward ? flux > 0 : flux < 0) ? moved : 0.;
                        const auto& packet = forward ? receipt.forward : receipt.backward;
                        // The MC retained-density guard acts on the donor
                        // stock scale. The idle direction has exact zero.
                        const double tolerance = fraction > 0. ? 3e-12 : 0.;
                        EXPECT_NEAR(packet.mass_kg, fraction * native[0], tolerance * native[0]);
                        EXPECT_NEAR(packet.channels[0], fraction * native[0], tolerance * native[0]);
                        for (std::size_t k = 0; k < raw.moments.size(); ++k)
                            EXPECT_NEAR(packet.channels[1 + k], fraction * raw.moments[k], tolerance * raw.moments[k]);
                    }
                }
                for (std::size_t c = 0; c < result.state.cells.size(); ++c)
                {
                    const auto& cell = result.state.cells[c];
                    const bool donor = is_donor(f.mesh->cell_centroid(static_cast<LO>(c)));
                    const double fraction = donor ? 1. - moved : moved;
                    const auto actual = eqmom_unpack_moments(schema, cell.number, cell.species_moles, cell.shape);
                    EXPECT_EQ(invert_eqmom_segment(schema, 0, actual.moments).status, EqmomInversionStatus::OneKernel);
                    EXPECT_NEAR(cell.species_moles[0], fraction * native[0], 3e-12 * native[0]);
                    for (std::size_t k = 0; k < raw.moments.size(); ++k)
                        EXPECT_NEAR(actual.moments[k], fraction * raw.moments[k], 3e-12 * raw.moments[k]);
                }

                // Corrupt only the owner's input. All ranks, including empty
                // owners, must reject before returning a transport result.
                const auto accepted = f.fields.cells;
                const bool reject_here = f.mesh->owned_cell_map()->getComm()->getRank() == 0;
                if (reject_here)
                    f.fields.cells.at(0).shape.omitted_mass_moment_segment = 1;
                EXPECT_ANY_THROW((void) f.advance(method, dt, {}, linear));
                for (std::size_t c = 0; c < accepted.size(); ++c)
                {
                    const auto& cell = f.fields.cells[c];
                    EXPECT_EQ(cell.number, accepted[c].number);
                    EXPECT_EQ(cell.species_moles, accepted[c].species_moles);
                    EXPECT_EQ(cell.shape.extra_scalars, accepted[c].shape.extra_scalars);
                    EXPECT_EQ(cell.shape.omitted_mass_moment_segment,
                        reject_here && c == 0 ? 1u : accepted[c].shape.omitted_mass_moment_segment);
                    EXPECT_EQ(cell.internal_energy_J, accepted[c].internal_energy_J);
                }
                f.fields.cells = accepted;
            }
        }
    }
}

TEST(LowMachEqmomTransportTest, KineticHaloGrowsWhenTwoSegmentsMeetAcrossOwners)
{
    Problem problem(cartesian({0., 1., 2., 3.}), {beta(.5, 1.), tail(1.)});
    check_ownership(*problem.mesh, 3, 3);
    problem.fields.native_pressure_receipts = true;
    for (std::size_t c = 0; c < problem.fields.cells.size(); ++c)
    {
        const auto x = problem.mesh->cell_centroid(static_cast<LO>(c)).x;
        auto moments = problem.blank();
        if (x < 2.)
            problem.atom(moments, x < 1. ? 0 : 1, .5, 0.);
        problem.set(c, moments);
    }
    for (const LO face : problem.carrier.owned_face_ids())
        for (double cut : {1., 2.})
            problem.flux_between(face, .5, [cut](const Vector& p) { return p.x < cut; });

    // Each Euler stage sends half the upstream stock. The middle donor
    // carries both lower-endpoint atoms in the second stage.
    EqmomKineticOptions options;
    options.cfl = .5;
    const auto result = problem.advance(Method::Kinetic, 2., options);
    EXPECT_EQ(result.substep_durations_s, (std::vector<double>{1., 1.}));
    check_conservation(problem, result);
    constexpr std::array first{.125, .25, .125}, second{0., .125, .375};
    for (std::size_t c = 0; c < result.state.cells.size(); ++c)
    {
        const auto i = static_cast<std::size_t>(problem.mesh->cell_centroid(static_cast<LO>(c)).x);
        const auto& cell = result.state.cells[c];
        const auto& schema = *result.state.schema;
        const auto moments = eqmom_unpack_moments(schema, cell.number, cell.species_moles, cell.shape);
        EXPECT_EQ(moments.segment(schema, 0).front(), first.at(i));
        EXPECT_EQ(moments.segment(schema, 1).front(), second.at(i));
        EXPECT_EQ(cell.species_moles.at(0), .5 * first.at(i) + second.at(i));
    }
    for (const LO face : problem.carrier.owned_face_ids())
        if (problem.mesh->is_interior_face(face))
        {
            const auto& receipt = result.owned_faces.at(problem.carrier.owned_row(face));
            const bool forward = problem.carrier.owned_value(face) > 0.;
            const double mass = problem.mesh->face_centroid(face).x < 1.5 ? .1875 : .4375;
            EXPECT_EQ(receipt.forward.mass_kg, forward ? mass : 0.);
            EXPECT_EQ(receipt.backward.mass_kg, forward ? 0. : mass);
            const double theta = mass * reference_temperature / pressure / .5;
            EXPECT_NEAR(receipt.integrated_theta, theta, 128 * epsilon * theta);
            EXPECT_EQ(receipt.integrated_slip_volume_m3, 0.);
        }
}

TEST(LowMachEqmomTransportTest, BudgetSnapshotsKeepTheAcceptedWorkOriginAndRejectEndpointLoss)
{
    Problem problem(cartesian({0., 1., 2.}), {beta(0., 1.), tail(1.)});
    check_ownership(*problem.mesh, 2, 2);
    std::vector<double> accepted(problem.fields.cells.size(), .25);
    for (std::size_t c = 0; c < problem.fields.cells.size(); ++c)
    {
        problem.set(c, problem.blank());
        problem.fields.cells[c].advected_material_volume_m3 = .125;
    }
    EqmomBudgetSnapshot initial, endpoint;
    initial.capture(problem.fields, accepted);
    for (auto& cell : problem.fields.cells)
        cell.advected_material_volume_m3 = .25;
    endpoint.capture(problem.fields);
    if (!problem.fields.cells.empty() && problem.mesh->cell_centroid(LO{0}).x < 1.)
        problem.fields.cells.front().advected_material_volume_m3 = 0.;

    // The accepted rows are independent of subsequent edits, even on empty owners.
    EXPECT_NO_THROW(check_eqmom_budget(*problem.mesh, initial, endpoint, {}, {}));
    endpoint.capture(problem.fields);
    EXPECT_THROW(check_eqmom_budget(*problem.mesh, initial, endpoint, {}, {}), std::invalid_argument);
}

TEST(LowMachEqmomTransportTest, StoppedSlipClearsTheSecondPacketButRetainsItsPressureTie)
{
    Problem problem(cartesian({0., 1., 2.}), {beta(.5, 1.), tail(1.)});
    check_ownership(*problem.mesh, 2, 2);
    problem.fields.native_pressure_receipts = true;
    const auto donor = [](const Vector& center) { return center.x < 1.; };
    auto occupied = problem.blank();
    problem.atom(occupied, 0, 1., 0.);
    const auto empty = problem.blank();
    constexpr double volume = .5 * reference_temperature / pressure;
    for (std::size_t c = 0; c < problem.fields.cells.size(); ++c)
    {
        const bool left = donor(problem.mesh->cell_centroid(static_cast<LO>(c)));
        problem.set(c, left ? occupied : empty);
        if (left)
            problem.fields.cells[c].advected_material_volume_m3 += .125;
    }
    EqmomKineticOptions options;
    options.cfl = .5;
    options.slip = [](const auto&, const auto& cell) { return Vector{cell.number > .75 ? 1. : 0., 0., 0.}; };
    const auto result = problem.advance(Method::Kinetic, 1., options);
    EXPECT_EQ(result.substep_durations_s, (std::vector<double>{.5, .5}));
    check_conservation(problem, result);
    for (std::size_t c = 0; c < result.state.cells.size(); ++c)
    {
        const auto& cell = result.state.cells[c];
        const bool left = donor(problem.mesh->cell_centroid(static_cast<LO>(c)));
        EXPECT_EQ(cell.number, .5);
        EXPECT_EQ(cell.advected_material_volume_m3, volume / 2. + (left ? .125 : 0.));
    }
    for (const LO face : problem.carrier.owned_face_ids())
    {
        const auto& receipt = result.owned_faces[problem.carrier.owned_row(face)];
        if (!problem.mesh->is_interior_face(face))
        {
            EXPECT_EQ(receipt.forward.mass_kg, 0.);
            EXPECT_EQ(receipt.backward.mass_kg, 0.);
            continue;
        }
        const bool forward = donor(problem.mesh->cell_centroid(problem.mesh->owner_cell(face)));
        const auto& sent = forward ? receipt.forward : receipt.backward;
        const auto& idle = forward ? receipt.backward : receipt.forward;
        EXPECT_EQ(sent.mass_kg, .25);
        EXPECT_EQ(sent.material_volume_m3, .5 * volume);
        EXPECT_EQ(sent.drift_momentum[0], .25);
        EXPECT_TRUE(std::ranges::all_of(idle.channels, [](double x) { return x == 0.; }));
        // Half the interval is directional. Both cells contribute half weight during the tie.
        EXPECT_EQ(receipt.integrated_theta, .75 * volume);
        EXPECT_EQ(receipt.integrated_slip_volume_m3, (forward ? .5 : -.5) * volume);
    }
}

TEST(LowMachEqmomTransportTest, EmptyKineticIntervalKeepsWorkAndPopulatesEveryReceipt)
{
    Problem problem(cartesian({0., 1., 2.}), {beta(0., 1.), tail(1.)});
    check_ownership(*problem.mesh, 2, 2);
    problem.fields.native_pressure_receipts = true;
    const EqmomExpandedLayout layout(*problem.fields.schema);
    for (std::size_t c = 0; c < problem.fields.cells.size(); ++c)
    {
        problem.set(c, problem.blank());
        problem.fields.cells[c].advected_material_volume_m3 = .125;
    }
    for (const LO face : problem.carrier.owned_face_ids())
        problem.flux_between(face, 2., [](const Vector& p) { return p.x < 1.; });

    EqmomKineticOptions options;
    options.max_substeps = 1;
    options.slip = [](const auto&, const auto&) -> Vector { throw std::logic_error("No kinetic samples expected."); };
    const auto result = problem.advance(Method::Kinetic, 1., options);
    EXPECT_EQ(result.substep_durations_s, (std::vector<double>{1.}));
    EXPECT_EQ(result.euler_stages, 1u);
    EXPECT_EQ(result.maximum_cfl, 0.);
    check_conservation(problem, result);
    for (const auto& cell : result.state.cells)
    {
        EXPECT_EQ(cell.advected_material_volume_m3, .125);
        EXPECT_EQ(cell.number, 0.);
    }
    EXPECT_EQ(result.owned_faces.size(), problem.mesh->num_owned_faces());
    for (const auto& face : result.owned_faces)
    {
        EXPECT_EQ(face.integrated_theta, 0.);
        EXPECT_EQ(face.integrated_slip_volume_m3, 0.);
        for (const auto* packet : {&face.forward, &face.backward})
        {
            EXPECT_EQ(packet->channels, std::vector<double>(layout.total_channels));
            EXPECT_EQ(packet->mass_kg, 0.);
            EXPECT_EQ(packet->material_volume_m3, 0.);
            EXPECT_EQ(packet->carrier_material_volume_m3, 0.);
            EXPECT_EQ(packet->momentum, (std::array<double, 3>{}));
            EXPECT_EQ(packet->drift_momentum, (std::array<double, 3>{}));
        }
    }
    if (!problem.fields.cells.empty() && problem.mesh->cell_centroid(LO{0}).x < 1.)
        problem.fields.cells.front().shape.extra_scalars.pop_back();
    EXPECT_ANY_THROW((void) problem.advance(Method::Kinetic, 1., options));
}

TEST(LowMachEqmomTransportTest, ClosedMinimumDiracCrossesIntoAnEmptyCell)
{
    constexpr double minimum_mass = .5, initial_count = .5, rate = .25, dt = .5;
    Problem problem(cartesian({0., 1., 2.}, {0., 1., 2.}), {beta(minimum_mass, 1.), tail(1.)});
    check_ownership(*problem.mesh, 4, 2);
    const auto empty = problem.blank();
    auto initial = empty;
    problem.atom(initial, 0, initial_count, 0.);
    for (std::size_t c = 0; c < problem.fields.cells.size(); ++c)
    {
        const auto center = problem.mesh->cell_centroid(static_cast<LO>(c));
        problem.set(c, center.x < 1. && center.y < 1. ? initial : empty);
    }
    for (const auto face : problem.carrier.owned_face_ids())
        problem.flux_between(face, rate, [](const Vector& center) { return center.x < 1.; });

    for (const auto method : methods)
    {
        SCOPED_TRACE(static_cast<int>(method));
        const auto result = problem.advance(method, dt);
        check_conservation(problem, result);
        for (std::size_t c = 0; c < result.state.cells.size(); ++c)
        {
            const auto center = problem.mesh->cell_centroid(static_cast<LO>(c));
            const auto& cell = result.state.cells[c];
            const auto moments =
                eqmom_unpack_moments(*result.state.schema, cell.number, cell.species_moles, cell.shape);
            if (center.y > 1.)
            {
                EXPECT_EQ(cell.number, 0.);
                EXPECT_EQ(moments.moments, empty.moments);
                continue;
            }
            EXPECT_GT(cell.number, 0.);
            EXPECT_LT(cell.number, initial_count);
            EXPECT_EQ(cell.species_moles.at(0), minimum_mass * cell.number);
            EXPECT_EQ(moments.segment(*result.state.schema, 0).front(), cell.number);
            EXPECT_TRUE(std::ranges::all_of(std::span(moments.moments).subspan(1), [](double m) { return m == 0.; }));
            const auto inverted = invert_eqmom_moments(*result.state.schema, moments);
            EXPECT_EQ(inverted.segments.at(0).status, EqmomInversionStatus::EndpointDirac);
        }
    }
}

TEST(LowMachEqmomTransportTest, BudgetWidthsAgreeBeforeTheCollectiveSum)
{
    const auto mesh = cartesian({0., 1.});
    check_ownership(*mesh, 1, 1);
    const auto comm = mesh->owned_cell_map()->getComm();
    const int rank = comm->getRank();
    const int ranks = comm->getSize();
    const std::array local{1., static_cast<double>(rank)};
    std::array global{-1., -1.};
    const auto short_input = std::span{local}.first(rank == 0 ? 1 : 2);
    EXPECT_THROW(sum_eqmom_budget(*comm, short_input, global), std::invalid_argument);
    if (ranks > 1)
    {
        EXPECT_THROW(
            sum_eqmom_budget(*comm, short_input, std::span{global}.first(short_input.size())), std::invalid_argument);
        const auto width = rank == 0 ? 0u : 2u;
        EXPECT_THROW(sum_eqmom_budget(*comm, std::span{local}.first(width), std::span{global}.first(width)),
            std::invalid_argument);
    }
    sum_eqmom_budget(*comm, {}, {});
    EXPECT_EQ(global[0], -1.);
    EXPECT_EQ(global[1], -1.);
    sum_eqmom_budget(*comm, local, global);
    EXPECT_EQ(global[0], ranks);
    EXPECT_EQ(global[1], .5 * ranks * (ranks - 1));
}

struct RestoreEnvironment
{
    const std::fenv_t& saved;
    ~RestoreEnvironment() { std::fesetenv(&saved); }
};

TEST(LowMachEqmomTransportTest, KineticCommitUsesTheRoundingModeAtAMassPivotSwitch)
{
    std::fenv_t saved;
    ASSERT_EQ(std::fegetenv(&saved), 0);
    const RestoreEnvironment restore{saved};
    ASSERT_EQ(std::fesetround(FE_TONEAREST), 0);

    Problem problem(cartesian({0., 1., 2.}), {beta(0., 3.), tail(3., 1)});
    check_ownership(*problem.mesh, 2, 2);
    auto donor = problem.blank();
    problem.atom(donor, 1, .5, 2.);
    auto receiver = problem.blank();
    // Density 1 - x on [0, 1] gives an omitted first moment of 1/6.
    for (std::size_t k = 0; k < problem.fields.schema->moment_width(0); ++k)
        receiver.moments[k] = 1. / ((k + 1) * (k + 2));
    const auto first_beta_moment = EqmomExpandedLayout(*problem.fields.schema).moment(0, 1);
    const auto is_receiver = [&](std::size_t c) { return problem.mesh->cell_centroid(static_cast<LO>(c)).x > 1.; };
    for (std::size_t c = 0; c < problem.fields.cells.size(); ++c)
    {
        problem.set(c, is_receiver(c) ? receiver : donor);
        if (is_receiver(c))
        {
            const auto& cell = problem.fields.cells[c];
            EXPECT_EQ(cell.shape.omitted_mass_moment_segment, 0u);
            EXPECT_EQ(expand_eqmom_cell(problem.fields, cell).at(first_beta_moment), 0x1.5555555555555p-3);
        }
    }

    EqmomKineticOptions options;
    options.slip = [](const auto& sample, const auto&)
    {
        if (sample.point.segment_index == 0)
        {
            EXPECT_EQ(std::fesetround(FE_UPWARD), 0);
        }
        return Vector{sample.point.segment_index == 1 ? 1. : 0., 0., 0.};
    };
    const auto result = problem.advance(Method::Kinetic, .75, options);
    EXPECT_EQ(result.euler_stages, 1u);
    for (std::size_t c = 0; c < result.state.cells.size(); ++c)
        if (is_receiver(c))
        {
            EXPECT_EQ(std::fegetround(), FE_UPWARD);
            const auto& cell = result.state.cells[c];
            // The incoming Gamma mass takes the pivot and makes the Beta moment explicit.
            EXPECT_EQ(cell.shape.omitted_mass_moment_segment, 1u);
            EXPECT_EQ(expand_eqmom_cell(result.state, cell).at(first_beta_moment), 0x1.5555555555556p-3);
        }
}

TEST(LowMachEqmomTransportTest, ExplicitSubstepsAgreeAcrossRoundingModesAndEmptyOwners)
{
    std::fenv_t saved;
    ASSERT_EQ(std::fegetenv(&saved), 0);
    const RestoreEnvironment restore{saved};
    for (const bool split : {true, false})
    {
        SCOPED_TRACE(split);
        ASSERT_EQ(std::fesetround(FE_TONEAREST), 0);
        // Partition across the face, then rotate the pair so only one rank owns cells.
        Problem p(split ? cartesian({0., 1., 2.}) : cartesian({0., 1.}, {0., 1., 2.}), {beta(0., 1.)});
        check_ownership(*p.mesh, 2, split ? 2 : 1);
        const auto donor = [split](const Vector& point) { return (split ? point.x : point.y) < 1.; };
        auto atom = p.blank();
        p.atom(atom, 0, .5, .5);
        for (std::size_t c = 0; c < p.fields.cells.size(); ++c)
            p.set(c, donor(p.mesh->cell_centroid(static_cast<LO>(c))) ? atom : p.blank());
        for (const auto face : p.carrier.owned_face_ids())
            p.flux_between(face, 3., donor);

        const auto comm = p.mesh->owned_cell_map()->getComm();
        ASSERT_EQ(std::fesetround(comm->getRank() == 0 ? FE_DOWNWARD : FE_UPWARD), 0);
        // The duration is the upper neighbor of 1/6. The donor must take two
        // half steps, including when the other rank owns only a vacuum.
        const auto linear = p.advance(Method::Linear, 0x1.5555555555556p-3);
        EXPECT_EQ(linear.substep_durations_s, (std::vector<double>{0x1.5555555555556p-4, 0x1.5555555555556p-4}));
        EXPECT_EQ(linear.euler_stages, 4u);

        for (const auto face : p.carrier.owned_face_ids())
            p.carrier.set_owned_value(face, 0.);
        EqmomKineticOptions kinetic;
        kinetic.cfl = 0x1.8000000000001p-2;
        kinetic.continuous_normal_speed_bound = [](std::size_t, const Vector&) { return 1.; };
        // Subtracting the first quarter leaves an inexact remainder. On
        // rank zero its downward-rounded half meets the speed bound exactly.
        constexpr double duration = 0x1.0000000000001p+0;
        const auto result = p.advance(Method::Kinetic, duration, kinetic);
        EXPECT_EQ(result.substep_durations_s, (std::vector<double>{duration / 4, kinetic.cfl, kinetic.cfl}));
        EXPECT_EQ(result.euler_stages, 3u);
        kinetic.max_substeps = 2;
        EXPECT_THROW((void) p.advance(Method::Kinetic, duration, kinetic), std::runtime_error);
    }
}

TEST(LowMachEqmomTransportTest, ImplicitSweepsAgreeAtARoundingBoundaryAndResetEmptyOwners)
{
    const auto mesh = cartesian({0., 1.});
    check_ownership(*mesh, 1, 1);
    const auto comm = mesh->owned_cell_map()->getComm();
    const int rank = comm->getRank();
    if (comm->getSize() > 1)
    {
        EqmomImplicitSweepBudget mismatch(*comm, rank == 0 ? 1 : 2);
        EXPECT_THROW((void) mismatch.reduce(0., 0.), std::invalid_argument);
    }

    std::fenv_t saved;
    ASSERT_EQ(std::fegetenv(&saved), 0);
    const RestoreEnvironment restore{saved};
    EqmomImplicitSweepBudget budget(*comm, 1);
    // The two adjacent binary64 values enclosing 2^-43 / 3 straddle
    // a legal stopping tolerance. The empty ranks round upward first.
    constexpr double lower = 0x1.5555555555555p-45;
    const double upper = std::nextafter(lower, inf);
    for (const bool owner_up : {false, true})
    {
        const bool upward = (rank == 0) == owner_up;
        EXPECT_EQ(std::fesetround(upward ? FE_UPWARD : FE_DOWNWARD), 0);
        const auto sums = budget.reset();
        if (!rank)
        {
            sums[0] += 0x1p-43;
            sums[1] += 3.;
        }
        const auto errors = budget.reduce(0., 0.);
        const bool round_up = comm->getSize() > 1 || owner_up;
        EXPECT_EQ(errors[2], round_up ? upper : lower);
        EXPECT_EQ(std::ranges::max(errors) <= lower, !round_up);
    }
    (void) budget.reset();
    EXPECT_EQ(budget.reduce(rank == 0 ? .25 : 0., rank == comm->getSize() - 1 ? .5 : 0.),
        (std::array<double, 3>{.25, .5, 0.}));
    const auto invalid = budget.reset();
    if (rank == 0)
        invalid[0] += std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW((void) budget.reduce(0., 0.), std::invalid_argument);
}

TEST(LowMachEqmomTransportTest, ImplicitHistoryFollowsTheRoundingModeAfterCaloricRecovery)
{
    std::fenv_t saved;
    ASSERT_EQ(std::fegetenv(&saved), 0);
    const RestoreEnvironment restore{saved};
    ASSERT_EQ(std::fesetround(FE_TONEAREST), 0);
    Problem problem(cartesian({0., 1., 2., 3., 4.}), {beta(0., 3.)});
    auto initial = problem.blank();
    // Density 1 - x on [0, 1] has half a bubble and half a kg. Its
    // omitted first moment is 1/6, which depends on the rounding mode.
    for (std::size_t k = 0; k < initial.moments.size(); ++k)
        initial.moments[k] = 1. / ((k + 1) * (k + 2));
    for (std::size_t c = 0; c < problem.fields.cells.size(); ++c)
        problem.set(c, initial);
    for (const auto face : problem.carrier.owned_face_ids())
        problem.flux_between(face, .25, [](const Vector& p) { return p.x < 2.; });
    const auto original = problem.fields.gas;
    const std::shared_ptr<const SpeciesCatalog> catalog(original, &original->catalog());
    problem.fields.gas = make_ideal_gas_mixture(catalog, {{2., reference_temperature, reference_energy}},
        original->bounds(), EnergyConvention::IncludesFormationEnergy, 1.,
        [](double, double, std::span<const double>)
        {
            EXPECT_EQ(std::fesetround(FE_UPWARD), 0);
            return std::pair{0., 0.};
        });
    const auto& fields = problem.fields;
    std::vector<double> nearest;
    if (!fields.cells.empty())
        nearest = expand_eqmom_cell(fields, fields.cells.front());
    const auto changed = problem.advance(Method::Implicit, .5);
    if (!fields.cells.empty())
    {
        EXPECT_EQ(std::fegetround(), FE_UPWARD);
        EXPECT_NE(nearest, expand_eqmom_cell(fields, fields.cells.front()));
    }
    ASSERT_EQ(std::fesetround(FE_UPWARD), 0);
    const auto fresh = problem.advance(Method::Implicit, .5);
    EXPECT_EQ(changed.sweeps, fresh.sweeps);
    EXPECT_EQ(changed.maximum_balance_residual, fresh.maximum_balance_residual);
    EXPECT_EQ(changed.maximum_stored_matrix_residual, fresh.maximum_stored_matrix_residual);
    for (std::size_t i = 0; i < fresh.state.cells.size(); ++i)
        EXPECT_EQ(expand_eqmom_cell(fields, changed.state.cells[i]), expand_eqmom_cell(fields, fresh.state.cells[i]));
    for (std::size_t i = 0; i < fresh.owned_faces.size(); ++i)
    {
        EXPECT_EQ(changed.owned_faces[i].forward.channels, fresh.owned_faces[i].forward.channels);
        EXPECT_EQ(changed.owned_faces[i].backward.channels, fresh.owned_faces[i].backward.channels);
    }
}

TEST(LowMachEqmomTransportTest, ImplicitConvergencePublishesTheIterateWhoseResidualWasChecked)
{
    Problem problem(cartesian({0., 1., 2.}), {beta(0., 1.)});
    check_ownership(*problem.mesh, 2, 2);
    auto initial = problem.blank();
    problem.atom(initial, 0, .5, .5);
    for (std::size_t c = 0; c < problem.fields.cells.size(); ++c)
        problem.set(c, initial);

    // A small but representable interior packet meets the residual tolerance
    // at the starting iterate. The next Jacobi update would change both cells.
    constexpr double rate = 0x1p-44, duration = .5;
    for (const auto face : problem.carrier.owned_face_ids())
        problem.flux_between(face, rate, [](const Vector& p) { return p.x < 1.; });
    const auto step = problem.advance(Method::Implicit, duration);
    EXPECT_EQ(step.sweeps, 0u);
    EXPECT_GT(step.maximum_balance_residual, 0.);
    EXPECT_GT(step.maximum_stored_matrix_residual, 0.);
    for (const auto& cell : step.state.cells)
    {
        EXPECT_EQ(cell.number, .5);
        EXPECT_EQ(cell.species_moles[0], .25);
    }
    for (const auto face : problem.carrier.owned_face_ids())
        if (problem.mesh->is_interior_face(face))
        {
            const auto& receipt = step.owned_faces[problem.carrier.owned_row(face)];
            EXPECT_EQ(receipt.forward.mass_kg + receipt.backward.mass_kg, .25 * duration * rate);
        }
    check_conservation(problem, step);
}

TEST(LowMachEqmomTransportTest, ImplicitWorkspaceReversesOwnerAndReplacesEmptySegmentHistory)
{
    Problem problem(cartesian({0., 1., 2.}), {beta(0., 1.), tail(1.)});
    check_ownership(*problem.mesh, 2, 2);
    problem.fields.native_pressure_receipts = true;
    EqmomImplicitWorkspace workspace;
    constexpr double rate = .5, duration = .5, work_origin = .25;
    for (const bool reverse : {false, true})
    {
        const auto donor = [reverse](const Vector& p) { return (p.x > 1.) == reverse; };
        auto initial = problem.blank();
        const std::size_t segment = reverse ? 1 : 0;
        constexpr double number = .5;
        const double mass = reverse ? 1. : .5;
        problem.atom(initial, segment, number, reverse ? 0. : .5);
        for (std::size_t c = 0; c < problem.fields.cells.size(); ++c)
        {
            const bool occupied = donor(problem.mesh->cell_centroid(static_cast<LO>(c)));
            problem.set(c, occupied ? initial : problem.blank());
            if (occupied)
                problem.fields.cells[c].advected_material_volume_m3 = work_origin;
        }
        for (const auto face : problem.carrier.owned_face_ids())
            problem.flux_between(face, rate, donor);
        problem.carrier.sync_ghosts();
        if (reverse)
        {
            // Only the populated cell calls the gas law. A failed setup can
            // leave partially written owned storage on the other ranks.
            const auto gas = problem.fields.gas;
            const std::shared_ptr<const SpeciesCatalog> catalog(gas, &gas->catalog());
            int failed = 0;
            problem.fields.gas = make_ideal_gas_mixture(catalog, {{2., reference_temperature, reference_energy}},
                gas->bounds(), EnergyConvention::IncludesFormationEnergy, 1.,
                [&](double, double, std::span<const double>) -> std::pair<double, double>
                {
                    failed = 1;
                    throw std::domain_error("Injected gas recovery failure.");
                });
            EXPECT_ANY_THROW((void) transport_eqmom_implicit(
                *problem.mesh, problem.carrier, problem.fields, duration, {}, &workspace));
            EXPECT_EQ(reduce(*problem.mesh, Teuchos::REDUCE_SUM, failed), 1);
            problem.fields.gas = gas;
        }
        const auto step =
            transport_eqmom_implicit(*problem.mesh, problem.carrier, problem.fields, duration, {}, &workspace);
        check_conservation(problem, step);

        // Backward Euler uses the final donor density. Each cell has unit volume.
        constexpr double remaining = number / (1. + duration * rate);
        constexpr double sent = number - remaining;
        const double moved_volume = sent * mass * reference_temperature / pressure;
        for (std::size_t c = 0; c < step.state.cells.size(); ++c)
        {
            const auto& cell = step.state.cells[c];
            const bool source = donor(problem.mesh->cell_centroid(static_cast<LO>(c)));
            const double expected = source ? remaining : sent;
            EXPECT_NEAR(cell.number, expected, 2e-12 * expected);
            EXPECT_NEAR(cell.species_moles[0], expected * mass, 2e-12 * expected * mass);
            const double work = source ? work_origin - moved_volume : moved_volume;
            EXPECT_NEAR(cell.advected_material_volume_m3, work, 2e-12 * work);
            const auto raw = eqmom_unpack_moments(*step.state.schema, cell.number, cell.species_moles, cell.shape);
            for (double value : raw.segment(*step.state.schema, 1 - segment))
                EXPECT_EQ(value, 0.);
        }
        for (const auto face : problem.carrier.owned_face_ids())
        {
            if (!problem.mesh->is_interior_face(face))
                continue;
            const auto& receipt = step.owned_faces[problem.carrier.owned_row(face)];
            const bool forward = donor(problem.mesh->cell_centroid(problem.mesh->owner_cell(face)));
            EXPECT_EQ((forward ? receipt.backward : receipt.forward).mass_kg, 0.);
            EXPECT_NEAR((forward ? receipt.forward : receipt.backward).mass_kg, sent * mass, 2e-12 * sent * mass);
            EXPECT_NEAR(receipt.integrated_theta, moved_volume / rate, 2e-12 * moved_volume / rate);
        }
    }
}

TEST(LowMachEqmomTransportTest, EmptyOwnersParticipateAndWorkspaceChecksTheCanonicalSchema)
{
    Problem problem(cartesian({0., 1.}), {beta(0., 1.), tail(1.)});
    check_ownership(*problem.mesh, 1, 1);
    auto moments = problem.blank();
    problem.uniform(moments, 0, .5);
    problem.atom(moments, 1, 1., 0.);
    for (std::size_t c = 0; c < problem.fields.cells.size(); ++c)
        problem.set(c, moments);
    for (const Method method : methods)
        check_conservation(problem, problem.advance(method, .25));

    EqmomImplicitWorkspace workspace;
    const auto first = transport_eqmom_implicit(*problem.mesh, problem.carrier, problem.fields, .25, {}, &workspace);
    check_conservation(problem, first);
    const auto original = problem.fields.schema;
    const auto original_buffers = workspace.buffers;
    std::vector<EqmomSegmentSpec> segments(original->segments().begin(), original->segments().end());
    ++segments.front().law_regime_tag; // Same widths and support, different closure identity.
    const auto& name = original->population();
    problem.fields.schema = std::make_shared<const EqmomPopulationSchema>(
        std::shared_ptr<const SpeciesCatalog>(problem.fields.gas, &problem.fields.gas->catalog()),
        original->catalog_fingerprint(), name, Flow::PhaseRoleDescriptor{Flow::PhaseRole::DispersedGas, name},
        original->mass_scale_kg(), std::vector<EqmomMassFraction>{{47, 1.}}, std::move(segments),
        original->lower_boundary_policy(), original->upper_boundary_policy());
    const auto second = transport_eqmom_implicit(*problem.mesh, problem.carrier, problem.fields, .25, {}, &workspace);
    EXPECT_NE(workspace.buffers, original_buffers);
    check_conservation(problem, second);
    const auto& comm = *problem.mesh->owned_cell_map()->getComm();
    if (comm.getSize() > 1)
    {
        if (comm.getRank() == 0)
            problem.fields.schema = original;
        EXPECT_ANY_THROW(
            (void) transport_eqmom_implicit(*problem.mesh, problem.carrier, problem.fields, .25, {}, &workspace));
    }
}

TEST(LowMachEqmomTransportTest, LinearInMassCounterflowHasIndependentDirectionalIntegrals)
{
    Problem problem(cartesian({0., 1., 2.}), {beta(0., 1., 1, 3), beta(1., 2., 2, 4)});
    check_ownership(*problem.mesh, 2, 2);
    const EqmomExpandedLayout layout(*problem.fields.schema);
    auto moments = problem.blank();
    problem.uniform(moments, 0, .5);
    problem.uniform(moments, 1, .5);
    constexpr double tangent_velocity = .125, dt = .25;
    for (std::size_t c = 0; c < problem.fields.cells.size(); ++c)
        problem.set(c, moments, reference_temperature, {}, {0., tangent_velocity, 0.});
    EqmomKineticOptions kinetic;
    kinetic.slip = [](const EqmomTransportSample& sample, const EqmomFamilyCellState&)
    { return Vector{.5 * (sample.point.physical_mass_kg - 1.), 0., 0.}; };
    const auto result = problem.advance(Method::Kinetic, dt, kinetic);
    check_conservation(problem, result);
    ASSERT_EQ(result.substep_durations_s.size(), 1u);

    for (const LO face : problem.carrier.owned_face_ids())
    {
        if (!problem.mesh->is_interior_face(face))
            continue;
        SCOPED_TRACE(face);
        const auto normal = problem.mesh->face_area_vector(face);
        const auto& receipt = result.owned_faces.at(problem.carrier.owned_row(face));
        for (const auto [segment, packet] :
            {std::pair{std::size_t{0}, normal.x > 0 ? &receipt.backward : &receipt.forward},
                {std::size_t{1}, normal.x > 0 ? &receipt.forward : &receipt.backward}})
        {
            // In the first segment, |u|=.5*(1-y); in the second, |u|=.5*y.
            // Integrate y^k|u| over the entire donor half-interval; the NDF is .5.
            const auto count_moment = [&](std::size_t k)
            {
                const double high = 1. / static_cast<double>(k + 2);
                return (.25 * dt * std::abs(normal.x)) * (segment == 0 ? 1. / static_cast<double>(k + 1) - high : high);
            };
            std::vector<double> expected(layout.total_channels);
            for (std::size_t k = 0; k < problem.fields.schema->moment_width(segment); ++k)
                expected[layout.moment(segment, k)] = count_moment(k);
            const double mass = std::fma(static_cast<double>(segment), count_moment(0), count_moment(1));
            expected[0] = mass;
            expected[layout.internal_energy] = reference_energy * mass;
            check_block(packet->channels, expected, count_moment(0), 2e-13);
            EXPECT_NEAR(packet->mass_kg, mass, 2e-13 * mass);
            EXPECT_NEAR(packet->material_volume_m3, mass * reference_temperature / pressure, 2e-13 * mass);
            EXPECT_NEAR(packet->momentum[1], mass * tangent_velocity, 2e-13 * mass);
            // The x momentum adds one signed power of the slip.
            const double drift =
                .5 * (segment == 0 ? count_moment(2) - count_moment(1) : count_moment(1) + count_moment(2));
            EXPECT_NEAR(packet->drift_momentum[0], drift, 2e-13 * mass);
            EXPECT_NEAR(packet->momentum[0], drift, 2e-13 * mass);
        }
        const double forward =
            receipt.forward.channels[layout.moment(0, 0)] + receipt.forward.channels[layout.moment(1, 0)];
        const double backward =
            receipt.backward.channels[layout.moment(0, 0)] + receipt.backward.channels[layout.moment(1, 0)];
        EXPECT_NEAR(forward - backward, 0., 2e-13 * forward);
        EXPECT_GT(std::abs(receipt.forward.mass_kg - receipt.backward.mass_kg), .01);
        EXPECT_GT(std::abs(receipt.forward.material_volume_m3 - receipt.backward.material_volume_m3), .002);
        EXPECT_GT(std::abs(receipt.forward.channels[layout.internal_energy] -
                           receipt.backward.channels[layout.internal_energy]),
            .001);
    }
}

TEST(LowMachEqmomTransportTest, MixedAffineLocalSlipIntegratesBothDirectionsAtMinimumOrder)
{
    auto cubic = beta(1., 27., 2, 3);
    cubic.coordinate = EqmomCoordinateKind::CubeRootPhysicalMass;
    Problem problem(cartesian({0., 1., 2.}), {cubic, beta(27., 35., 1, 2)});
    check_ownership(*problem.mesh, 2, 2);
    constexpr double number = 1. / 32, dt = .25, speed = 1. / 16;
    auto initial = problem.blank();
    problem.uniform(initial, 0, number);
    problem.uniform(initial, 1, number);
    for (std::size_t cell = 0; cell < problem.fields.cells.size(); ++cell)
        problem.set(cell, initial);
    EqmomKineticOptions options;
    options.slip = [](const EqmomTransportSample& sample, const EqmomFamilyCellState&)
    {
        const auto x = sample.point.local_coordinate;
        return Vector{sample.point.segment_index == 0 ? speed * (1. + x) : -speed * (2. - x), 0., 0.};
    };
    const auto transported = problem.advance(Method::Kinetic, dt, options);
    ASSERT_EQ(transported.substep_durations_s.size(), 1u);
    check_conservation(problem, transported);

    // For uniform x on [0,1], integrate x^k times the signed-speed magnitude.
    // The two integrals at k=0 agree, while each physical kg packet differs.
    constexpr std::array cubic_kg{1., 6., 12., 8.}; // (1+2x)^3
    constexpr std::array affine_kg{27., 8.};
    const EqmomExpandedLayout layout(*problem.fields.schema);
    double maximum_error = 0;
    const auto check_positive = [&](double actual, double expected)
    {
        ASSERT_GT(expected, 0.);
        const double error = std::abs(actual - expected) / expected;
        EXPECT_LE(error, 4096 * epsilon);
        maximum_error = std::max(maximum_error, error);
    };
    for (const LO face : problem.carrier.owned_face_ids())
    {
        const auto& receipt = transported.owned_faces.at(problem.carrier.owned_row(face));
        if (!problem.mesh->is_interior_face(face))
        {
            EXPECT_EQ(receipt.forward.mass_kg, 0.);
            EXPECT_EQ(receipt.backward.mass_kg, 0.);
            continue;
        }
        const auto normal = problem.mesh->face_area_vector(face);
        const auto& positive = normal.x > 0 ? receipt.forward : receipt.backward;
        const auto& negative = normal.x > 0 ? receipt.backward : receipt.forward;
        const double factor = number * dt * speed * std::abs(normal.x);
        const auto packet_moment = [&](bool forward, std::size_t k)
        {
            const double a = 1. / (k + 1), b = 1. / (k + 2);
            return factor * (forward ? a + b : 2 * a - b);
        };
        Sum positive_kg, negative_kg;
        for (std::size_t k = 0; k < cubic_kg.size(); ++k)
            positive_kg += cubic_kg[k] * packet_moment(true, k);
        for (std::size_t k = 0; k < affine_kg.size(); ++k)
            negative_kg += affine_kg[k] * packet_moment(false, k);
        for (std::size_t r = 0; r < 2; ++r)
            for (std::size_t k = 0; k < problem.fields.schema->moment_width(r); ++k)
            {
                const auto column = layout.moment(r, k);
                check_positive((r == 0 ? positive : negative).channels[column], packet_moment(r == 0, k));
                EXPECT_EQ((r == 0 ? negative : positive).channels[column], 0.);
            }
        check_positive(positive.mass_kg, positive_kg.value());
        check_positive(negative.mass_kg, negative_kg.value());
        check_positive(positive.channels.front(), positive_kg.value());
        check_positive(negative.channels.front(), negative_kg.value());
        check_positive(positive.material_volume_m3, positive_kg.value() * reference_temperature / pressure);
        check_positive(negative.material_volume_m3, negative_kg.value() * reference_temperature / pressure);
        EXPECT_NEAR(positive.channels[layout.moment(0, 0)] - negative.channels[layout.moment(1, 0)], 0.,
            4096 * epsilon * (packet_moment(true, 0) + packet_moment(false, 0)));
        EXPECT_GT(negative.mass_kg, positive.mass_kg);
    }
    std::ostringstream metric;
    metric << std::scientific << reduce(*problem.mesh, Teuchos::REDUCE_MAX, maximum_error);
    testing::Test::RecordProperty("max_affine_local_directional_relative_error", metric.str());
}

TEST(LowMachEqmomTransportTest, CubicAffineKgSlipNeedsFourPointsForDegreeSeven)
{
    constexpr double stock = 1. / 32, dt = .125, speed = .125, slope = .03125;
    constexpr std::array coefficient{1., 6., 12., 8.}; // kg = (1+2x)^3.
    std::array<double, 2> relative_error{};
    for (unsigned q : {3u, 4u})
    {
        SCOPED_TRACE(q);
        auto spec = beta(1., 27., 2, q);
        spec.coordinate = EqmomCoordinateKind::CubeRootPhysicalMass;
        Problem problem(cartesian({0., 1., 2.}, {0., 1., 2.}), {spec});
        check_ownership(*problem.mesh, 4, 2);
        auto initial = problem.blank();
        problem.uniform(initial, 0, stock);
        for (std::size_t cell = 0; cell < problem.fields.cells.size(); ++cell)
        {
            const auto position = problem.mesh->cell_centroid(static_cast<LO>(cell));
            problem.set(
                cell, initial, reference_temperature, {}, {position.y < 1. ? 1. : -1., position.x < 1. ? -1. : 1., 0.});
        }
        // Recirculate each size independently. The transported measure stays
        // uniform, so any fourth-moment discrepancy is from the face rule.
        EqmomKineticOptions options;
        options.slip = [](const EqmomTransportSample& sample, const EqmomFamilyCellState& donor)
        {
            const double magnitude = speed + slope * sample.point.physical_mass_kg;
            return Vector{magnitude * donor.velocity.x, magnitude * donor.velocity.y, 0.};
        };
        const auto result = problem.advance(Method::Kinetic, dt, options);
        ASSERT_EQ(result.substep_durations_s.size(), 1u);
        check_conservation(problem, result);

        // The q=3 reference is the analytic uniform Gauss rule. For q=4
        // integrate the polynomial directly, including the degree-seven term.
        const double offset = std::sqrt(3. / 5.) / 2;
        const std::array x{.5 - offset, .5, .5 + offset};
        constexpr std::array w{5. / 18., 4. / 9., 5. / 18.};
        const auto integrated = [&](std::size_t k)
        {
            Sum weighted;
            weighted += speed / (k + 1);
            for (std::size_t j = 0; j < coefficient.size(); ++j)
                weighted += slope * coefficient[j] / (k + j + 1);
            return stock * dt * weighted.value();
        };
        const auto reference = [&](std::size_t k)
        {
            if (q == 4)
                return integrated(k);
            Sum weighted;
            for (std::size_t j = 0; j < x.size(); ++j)
                weighted += w[j] * std::pow(x[j], k) * (speed + slope * std::pow(1 + 2 * x[j], 3));
            return stock * dt * weighted.value();
        };
        const EqmomExpandedLayout layout(*problem.fields.schema);
        for (const LO face : problem.carrier.owned_face_ids())
        {
            if (!problem.mesh->is_interior_face(face))
                continue;
            const auto& receipt = result.owned_faces.at(problem.carrier.owned_row(face));
            const auto area = problem.mesh->face_area_vector(face);
            const auto center = problem.mesh->face_centroid(face);
            const double orientation = area.x * (center.y < 1. ? 1. : -1.) + area.y * (center.x < 1. ? -1. : 1.);
            const auto& packet = orientation > 0 ? receipt.forward : receipt.backward;
            Sum mass;
            for (std::size_t k = 0; k < 5; ++k)
                EXPECT_NEAR(packet.channels[layout.moment(0, k)], reference(k), 4096 * epsilon * reference(k));
            for (std::size_t k = 0; k < coefficient.size(); ++k)
                mass += coefficient[k] * reference(k);
            EXPECT_NEAR(packet.mass_kg, mass.value(), 4096 * epsilon * mass.value());
            EXPECT_NEAR(packet.channels.front(), mass.value(), 4096 * epsilon * mass.value());
            relative_error[q - 3] = std::abs(packet.channels[layout.moment(0, 4)] - integrated(4)) / integrated(4);
        }
        relative_error[q - 3] = reduce(*problem.mesh, Teuchos::REDUCE_MAX, relative_error[q - 3]);
    }
    EXPECT_GT(relative_error[0], 4096 * epsilon);
    EXPECT_LE(relative_error[1], 4096 * epsilon);
    std::ostringstream degree_seven, fourth_order_rule;
    degree_seven << std::scientific << relative_error[0];
    fourth_order_rule << std::scientific << relative_error[1];
    testing::Test::RecordProperty("degree_seven_q3_relative_integration_error", degree_seven.str());
    testing::Test::RecordProperty("degree_seven_q4_relative_integration_error", fourth_order_rule.str());
}

TEST(LowMachEqmomTransportTest, NearUnitCflReservesOneFrozenDonorAgainstTwoFaces)
{
    Problem problem(cartesian({0., 1., 2., 3.}), {beta(0., 1.), tail(1.)});
    check_ownership(*problem.mesh, 3, 3);
    constexpr double transfer_rate = .5, occupancy = .5;
    for (std::size_t c = 0; c < problem.fields.cells.size(); ++c)
    {
        const auto position = problem.mesh->cell_centroid(static_cast<LO>(c));
        auto moments = problem.blank();
        if (position.x > 1. && position.x < 2.)
            problem.atom(moments, 1, occupancy, 0.);
        problem.set(c, moments);
    }
    for (const LO face : problem.carrier.owned_face_ids())
        problem.flux_between(face, transfer_rate, [](const Vector& p) { return p.x > 1. && p.x < 2.; });
    EqmomKineticOptions kinetic;
    kinetic.cfl = 1.;
    const auto result = problem.advance(Method::Kinetic, 1., kinetic);
    check_conservation(problem, result);
    ASSERT_EQ(result.substep_durations_s.size(), 1u);
    EXPECT_NEAR(result.maximum_cfl, 1., 64 * epsilon);
    for (std::size_t c = 0; c < result.state.cells.size(); ++c)
    {
        const auto position = problem.mesh->cell_centroid(static_cast<LO>(c));
        const bool exhausted = position.x > 1. && position.x < 2.;
        const auto& cell = result.state.cells[c];
        EXPECT_NEAR(cell.number, exhausted ? 0. : .5 * occupancy, 128 * epsilon * occupancy);
        EXPECT_NEAR(cell.advected_material_volume_m3,
            exhausted ? 0. : .5 * occupancy * reference_temperature / pressure, 128 * epsilon * occupancy);
    }
}

TEST(LowMachEqmomTransportTest, TwoStageLimiterIntersectsAllOutgoingTracesAndTheRetainedCone)
{
    Problem problem(cartesian({0., 1., 2., 3.}, {0., 1., 2., 3.}), {beta(0., 1.), tail(1.)});
    check_ownership(*problem.mesh, 9, 3);
    const auto center = [](const Vector& p) { return p.x > 1. && p.x < 2. && p.y > 1. && p.y < 2.; };
    const auto enriched = [](const Vector& p)
    { return (p.x > 2. && p.y > 1. && p.y < 2.) || (p.y > 2. && p.x > 1. && p.x < 2.); };
    constexpr double stock = .25, rate = .25;
    for (std::size_t c = 0; c < problem.fields.cells.size(); ++c)
    {
        const auto position = problem.mesh->cell_centroid(static_cast<LO>(c));
        auto moments = problem.blank();
        problem.atom(moments, 0, stock * (enriched(position) ? 7. : 1.), .5);
        problem.atom(moments, 1, stock, 0.);
        problem.set(c, moments);
    }
    for (const LO face : problem.carrier.owned_face_ids())
    {
        if (!problem.mesh->is_interior_face(face))
            continue;
        const auto a = problem.mesh->cell_centroid(problem.mesh->owner_cell(face));
        const auto b = problem.mesh->cell_centroid(problem.mesh->neighbor_cell(face));
        if (center(a) && enriched(b))
            problem.carrier.set_owned_value(face, rate);
        else if (enriched(a) && center(b))
            problem.carrier.set_owned_value(face, -rate);
    }

    // Independent centered reconstruction on unit cells. Each unlimited trace
    // alone spends 5/8 of the first segment. The two faces together spend 5/4.
    constexpr double unlimited_trace = stock + (7. * stock - stock) / 4.;
    EXPECT_GT(stock - rate * unlimited_trace, 0.);
    EXPECT_LT(stock - 2. * rate * unlimited_trace, 0.);
    const EqmomExpandedLayout layout(*problem.fields.schema);
    for (const auto limiter : {EqmomLinearLimiter::RealizabilityOnly, EqmomLinearLimiter::TvdMc})
    {
        SCOPED_TRACE(static_cast<int>(limiter));
        EqmomLinearOptions options;
        options.limiter = limiter;
        const auto result = problem.advance(Method::Linear, 1., {}, options);
        check_conservation(problem, result);
        EXPECT_EQ(result.euler_stages, 2u);
        EXPECT_NEAR(result.maximum_cfl, .5, 64 * epsilon);
        if (limiter == EqmomLinearLimiter::RealizabilityOnly)
            EXPECT_GT(result.retained_limited_donors, 0u);
        for (std::size_t c = 0; c < result.state.cells.size(); ++c)
        {
            const auto cell = static_cast<LO>(c);
            if (!center(problem.mesh->cell_centroid(cell)))
                continue;
            const auto block = expand_eqmom_cell(result.state, result.state.cells[c]);
            EXPECT_GT(block[layout.moment(0, 0)], 0.);
            EXPECT_NEAR(block[layout.moment(0, 1)], .5 * block[layout.moment(0, 0)], 128 * epsilon * stock);
            EXPECT_NEAR(block[layout.moment(1, 1)], 0., 128 * epsilon * stock);
        }
    }
}

TEST(LowMachEqmomTransportTest, LinearRetainedMomentConditioningUsesTheActualDebit)
{
    Problem problem(cartesian({0., 1., 2.}), {beta(.5, 1., 2, 4)});
    check_ownership(*problem.mesh, 2, 2);
    const EqmomExpandedLayout layout(*problem.fields.schema);
    // For the atom at local coordinate .5 the cells hold 1 and 51/4. A
    // half-slope trace sends (1 + (51/4 - 1)/4)/4 = 63/64. Although
    // realizable, its remainder amplifies relative errors by 127.
    // The quarter slope sends 79/128, leaving 49/128 and 1711/128.
    // Stage two uses an eighth slope and sends 1223/4096.
    constexpr double sent_fraction = .5 * (79. / 128. + 1223. / 4096.);
    // A second atom at the lower endpoint keeps total count well
    // conditioned while the higher moments still cancel. Its debits
    // are 1/4 and (3/4 + (5/4 - 3/4)/16)/4 = 25/128.
    for (const double lower : {0., 1.})
        for (const bool from_left : {true, false})
            for (const double count : {.25, 0x1p-120})
            {
                SCOPED_TRACE(::testing::Message() << lower << ' ' << from_left << ' ' << count);
                const double lower_sent = lower * (57. / 256.);
                const double total_sent = sent_fraction + lower_sent;
                const auto donor = [from_left](const Vector& p) { return (p.x < 1.) == from_left; };
                for (size_t c = 0; c < problem.fields.cells.size(); ++c)
                {
                    auto moments = problem.blank();
                    const bool upstream = donor(problem.mesh->cell_centroid(static_cast<LO>(c)));
                    problem.atom(moments, 0, count * (upstream ? 1. : 51. / 4.), .5);
                    problem.atom(moments, 0, lower * count, 0.);
                    problem.set(c, moments);
                }
                for (const auto face : problem.carrier.owned_face_ids())
                    problem.flux_between(face, .25, donor);

                const auto result = problem.advance(Method::Linear, 1.);
                check_conservation(problem, result);
                EXPECT_EQ(result.euler_stages, 2u);
                for (size_t c = 0; c < result.state.cells.size(); ++c)
                {
                    const bool upstream = donor(problem.mesh->cell_centroid(static_cast<LO>(c)));
                    EXPECT_EQ(result.state.cells[c].number,
                        count * (lower + (upstream ? 1. - total_sent : 51. / 4. + total_sent)));
                }
                for (const auto face : problem.carrier.owned_face_ids())
                    if (problem.mesh->is_interior_face(face))
                    {
                        const auto& receipt = result.owned_faces.at(problem.carrier.owned_row(face));
                        const bool forward = problem.carrier.owned_value(face) > 0.;
                        const auto& sent = forward ? receipt.forward : receipt.backward;
                        const auto& reverse = forward ? receipt.backward : receipt.forward;
                        EXPECT_EQ(reverse.mass_kg, 0.);
                        EXPECT_EQ(sent.mass_kg, count * (.75 * sent_fraction + .5 * lower_sent));
                        EXPECT_EQ(sent.channels.at(layout.moment(0, 0)), count * total_sent);
                        for (size_t k = 1; k < 5; ++k)
                            EXPECT_EQ(sent.channels.at(layout.moment(0, k)),
                                std::ldexp(count * sent_fraction, -static_cast<int>(k)));
                    }
            }
}

TEST(LowMachEqmomTransportTest, TvdMcReturnsTheWholeUnrepresentableFacePacket)
{
    Problem problem(cartesian({0., 1., 2.}), {beta(0., 1.), tail(1.)});
    check_ownership(*problem.mesh, 2, 2);
    auto moments = problem.blank();
    problem.atom(moments, 0, .25, .5);
    problem.atom(moments, 1, .125, 0.);
    for (std::size_t c = 0; c < problem.fields.cells.size(); ++c)
        problem.set(c, moments);
    for (const LO face : problem.carrier.owned_face_ids())
        problem.flux_between(face, std::numeric_limits<double>::denorm_min(), [](const Vector& p) { return p.x < 1.; });
    EqmomLinearOptions options;
    options.limiter = EqmomLinearLimiter::TvdMc;
    const auto result = problem.advance(Method::Linear, .5, {}, options);
    check_conservation(problem, result);
    EXPECT_EQ(result.euler_stages, 2u);
    EXPECT_GT(result.returned_packets, 0u);
    for (const auto& face : result.owned_faces)
        for (const auto* packet : {&face.forward, &face.backward})
        {
            for (const double value : packet->channels)
                EXPECT_NEAR(value, 0., std::numeric_limits<double>::denorm_min());
            EXPECT_NEAR(packet->material_volume_m3, 0., std::numeric_limits<double>::denorm_min());
        }
}

TEST(LowMachEqmomTransportTest, SubcycledLinearTransportStartsEachPairFromItsPublishedMidpoint)
{
    Problem problem(cartesian({0., 1., 2.}), {beta(0., 1.), tail(1.)});
    check_ownership(*problem.mesh, 2, 2);
    problem.fields.native_pressure_receipts = true;
    const auto donor = [](const Vector& center) { return center.x < 1.; };
    auto moments = problem.blank();
    problem.atom(moments, 0, .5, .5);
    problem.atom(moments, 1, .125, 0.);
    for (std::size_t c = 0; c < problem.fields.cells.size(); ++c)
        problem.set(c, donor(problem.mesh->cell_centroid(static_cast<LO>(c))) ? moments : problem.blank());
    for (const LO face : problem.carrier.owned_face_ids())
        problem.flux_between(face, .5, donor);
    const auto initial = problem.fields;
    for (const auto limiter : {EqmomLinearLimiter::RealizabilityOnly, EqmomLinearLimiter::TvdMc})
    {
        problem.fields = initial;
        EqmomLinearOptions options;
        options.limiter = limiter;
        const auto combined = problem.advance(Method::Linear, 2., {}, options);
        check_conservation(problem, combined);
        EXPECT_EQ(combined.substep_durations_s, (std::vector<double>{1., 1.}));
        const auto first = problem.advance(Method::Linear, 1., {}, options);
        problem.fields = first.state;
        const auto second = problem.advance(Method::Linear, 1., {}, options);
        for (std::size_t c = 0; c < combined.state.cells.size(); ++c)
        {
            const auto& cell = combined.state.cells[c];
            const auto& expected = second.state.cells[c];
            EXPECT_EQ(expand_eqmom_cell(combined.state, cell), expand_eqmom_cell(second.state, expected));
            EXPECT_EQ(cell.advected_material_volume_m3, expected.advected_material_volume_m3);
            EXPECT_EQ(cell.temperature_seed_K, expected.temperature_seed_K);
            EXPECT_EQ(cell.shape, expected.shape);
        }
        for (std::size_t f = 0; f < combined.owned_faces.size(); ++f)
        {
            const auto& face = combined.owned_faces[f];
            const auto& a = first.owned_faces[f];
            const auto& b = second.owned_faces[f];
            const double theta = a.integrated_theta + b.integrated_theta;
            EXPECT_NEAR(face.integrated_theta, theta, 16 * epsilon * std::abs(theta));
            for (auto packet : {&EqmomFaceReceipt::forward, &EqmomFaceReceipt::backward})
            {
                const double mass = (a.*packet).mass_kg + (b.*packet).mass_kg;
                EXPECT_NEAR((face.*packet).mass_kg, mass, 16 * epsilon * std::abs(mass));
            }
        }
    }
}

TEST(LowMachEqmomTransportTest, LinearVacuumDonorsKeepCanonicalReceiptsAndCfl)
{
    Problem problem(cartesian({0., 1., 2.}), {beta(0., 1.), tail(1.)});
    check_ownership(*problem.mesh, 2, 2);
    problem.fields.native_pressure_receipts = true;
    constexpr double rate = .5, duration = 2.;
    const auto donor = [](const Vector& center) { return center.x > 1.; };
    for (const auto face : problem.carrier.owned_face_ids())
        problem.flux_between(face, rate, donor);

    const auto empty = problem.blank();
    for (const auto limiter : {EqmomLinearLimiter::RealizabilityOnly, EqmomLinearLimiter::TvdMc})
        for (const double initial_work : {0., .25})
        {
            SCOPED_TRACE(::testing::Message() << static_cast<int>(limiter) << ' ' << initial_work);
            for (std::size_t c = 0; c < problem.fields.cells.size(); ++c)
            {
                problem.set(c, empty);
                if (donor(problem.mesh->cell_centroid(static_cast<LO>(c))))
                    problem.fields.cells[c].advected_material_volume_m3 = initial_work;
            }

            EqmomLinearOptions options;
            options.limiter = limiter;
            const auto result = problem.advance(Method::Linear, duration, {}, options);
            EXPECT_EQ(result.substep_durations_s, (std::vector<double>{1., 1.}));
            EXPECT_EQ(result.euler_stages, 4u);
            EXPECT_EQ(result.maximum_cfl, .5);
            EXPECT_EQ(result.limited_donors, 0u);
            EXPECT_EQ(result.retained_limited_donors, 0u);
            EXPECT_EQ(result.returned_packets, 0u);

            // Two half-CFL Euler stages averaged with their starting stock retain 5/8 per substep.
            const double retained = initial_work * (.625 * .625);
            const double sent = initial_work - retained;
            for (std::size_t c = 0; c < result.state.cells.size(); ++c)
            {
                const auto& cell = result.state.cells[c];
                EXPECT_EQ(cell.number, 0.);
                EXPECT_EQ(cell.advected_material_volume_m3,
                    donor(problem.mesh->cell_centroid(static_cast<LO>(c))) ? retained : sent);
            }
            for (const auto face : problem.carrier.owned_face_ids())
            {
                const auto& receipt = result.owned_faces.at(problem.carrier.owned_row(face));
                const double oriented_rate = problem.carrier.owned_value(face);
                EXPECT_EQ(receipt.forward.material_volume_m3, oriented_rate > 0. ? sent : 0.);
                EXPECT_EQ(receipt.backward.material_volume_m3, oriented_rate < 0. ? sent : 0.);
                EXPECT_EQ(receipt.integrated_theta, oriented_rate == 0. ? 0. : sent / rate);
                EXPECT_EQ(receipt.integrated_slip_volume_m3, 0.);
                for (const auto* packet : {&receipt.forward, &receipt.backward})
                {
                    EXPECT_EQ(packet->mass_kg, 0.);
                    EXPECT_TRUE(std::ranges::all_of(packet->channels, [](double amount) { return amount == 0.; }));
                }
            }
            options.max_substeps = 1;
            EXPECT_ANY_THROW((void) problem.advance(Method::Linear, duration, {}, options));
        }
}

TEST(LowMachEqmomTransportTest, LinearVacuumDonorStillRejectsUnrepresentableNeighborStock)
{
    Problem problem(cartesian({0., 1., 3.}), {beta(0., 1.), tail(1.)});
    check_ownership(*problem.mesh, 2, 2);
    const auto donor = [](const Vector& center) { return center.x > 1.; };
    for (std::size_t c = 0; c < problem.fields.cells.size(); ++c)
    {
        problem.set(c, problem.blank());
        if (!donor(problem.mesh->cell_centroid(static_cast<LO>(c))))
            problem.fields.cells[c].advected_material_volume_m3 = std::numeric_limits<double>::max();
    }
    for (const auto face : problem.carrier.owned_face_ids())
        problem.flux_between(face, .25, donor);

    // The finite native work in the narrow receiver overflows only when scaled onto the donor stencil.
    EXPECT_ANY_THROW((void) problem.advance(Method::Linear, .5));
}

TEST(LowMachEqmomTransportTest, ThermalMixingSeparatesEosVolumeFromAdvectedVolume)
{
    Problem problem(cartesian({0., 1., 2.}), {beta(0., 1.), tail(1.)}, true);
    check_ownership(*problem.mesh, 2, 2);
    for (std::size_t c = 0; c < problem.fields.cells.size(); ++c)
    {
        const bool cold = problem.mesh->cell_centroid(static_cast<LO>(c)).x < 1.;
        auto moments = problem.blank();
        problem.atom(moments, cold ? 0 : 1, .25, cold ? .5 : 0.);
        const double temperature = cold ? 1. : 3.;
        problem.set(c, moments, temperature, std::fma(temperature, temperature, -4.));
    }
    for (const LO face : problem.carrier.owned_face_ids())
        problem.flux_between(face, .25, [](const Vector& p) { return p.x > 1.; });
    for (const auto method : methods)
    {
        SCOPED_TRACE(static_cast<int>(method));
        const auto result = problem.advance(method, 1.);
        check_conservation(problem, result);
        if (method == Method::Implicit)
        {
            EXPECT_GT(result.sweeps, 0u);
            EXPECT_LE(result.maximum_stored_matrix_residual, 2e-13);
        }
        double local_gap = 0;
        for (std::size_t c = 0; c < result.state.cells.size(); ++c)
        {
            if (problem.mesh->cell_centroid(static_cast<LO>(c)).x >= 1.)
                continue;
            const auto& cell = result.state.cells[c];
            const double mass = cell.species_moles.front();
            const double specific_energy = cell.internal_energy_J / mass;
            const double eos_volume = mass * std::sqrt(specific_energy + 4.) / pressure;
            const double native_hot_mass = mass - .125;
            const double transported_volume = (.125 + 3. * native_hot_mass) / pressure;
            EXPECT_NEAR(recover_eqmom_cell(result.state, cell).volume_m3, eos_volume, 8e-13 * eos_volume);
            EXPECT_NEAR(cell.advected_material_volume_m3, transported_volume, 8e-13 * eos_volume);
            local_gap = eos_volume - cell.advected_material_volume_m3;
        }
        EXPECT_GT(reduce(*problem.mesh, Teuchos::REDUCE_MAX, local_gap), .001);
    }
}

TEST(LowMachEqmomTransportTest, PrescribedCarrierCapillarityUsesBetaAndGammaSampleVolumesForSlipPackets)
{
    Problem problem(cartesian({0., 1., 2.}), {beta(0., 1.), tail(1., 1, 4)});
    check_ownership(*problem.mesh, 2, 2);
    auto moments = problem.blank();
    problem.uniform(moments, 0, .5);
    auto gamma = moments.segment(*problem.fields.schema, 1);
    double moment = .25;
    for (std::size_t k = 0; k < gamma.size(); ++k)
    {
        gamma[k] = moment;
        moment *= .25 * static_cast<double>(k + 1);
    }
    const auto rule =
        build_eqmom_quadrature(*problem.fields.schema, moments, invert_eqmom_moments(*problem.fields.schema, moments));
    ASSERT_GT(rule.segment(0).size(), 1u);
    ASSERT_GT(rule.segment(1).size(), 1u);

    constexpr double sigma = .375, dt = .25, sphere_factor = 4. * std::numbers::pi / 3.;
    double expected_volume = 0., expected_packet_volume = 0.;
    for (const auto& point : rule.points)
    {
        const double target = point.physical_mass_kg * reference_temperature;
        double lo = 0., hi = std::cbrt(target / (sphere_factor * pressure));
        for (int i = 0; i < 64; ++i)
        {
            const double r = std::midpoint(lo, hi);
            if (sphere_factor * r * r * (pressure * r + 2. * sigma) < target)
                lo = r;
            else
                hi = r;
        }
        const double r = std::midpoint(lo, hi);
        const double volume = sphere_factor * r * r * r;
        expected_volume += point.weight * volume;
        expected_packet_volume += .25 * r * point.weight * volume * dt;
    }
    for (std::size_t c = 0; c < problem.fields.cells.size(); ++c)
    {
        const bool donor = problem.mesh->cell_centroid(static_cast<LO>(c)).x < 1.;
        problem.set(c, donor ? moments : problem.blank());
        auto& cell = problem.fields.cells[c];
        cell.temperature_seed_K = reference_temperature;
        cell.prescribed_surface_tension_N_per_m = sigma;
        const auto recovered = recover_eqmom_cell(problem.fields, cell);
        if (donor)
        {
            EXPECT_LT(recovered.volume_m3, cell.advected_material_volume_m3);
            EXPECT_NEAR(recovered.volume_m3, expected_volume, 4e-13 * expected_volume);
        }
        cell.advected_material_volume_m3 = recovered.volume_m3;
    }

    EqmomKineticOptions kinetic;
    kinetic.slip = [](const EqmomTransportSample& sample, const EqmomFamilyCellState&)
    { return Vector{.25 * sample.radius_m, 0., 0.}; };
    const auto result = problem.advance(Method::Kinetic, dt, kinetic);
    check_conservation(problem, result);
    ASSERT_EQ(result.euler_stages, 1u);
    for (const auto f : problem.carrier.owned_face_ids())
        if (problem.mesh->is_interior_face(f))
        {
            const auto& receipt = result.owned_faces.at(problem.carrier.owned_row(f));
            const bool forward = problem.mesh->face_area_vector(f).x > 0.;
            EXPECT_NEAR((forward ? receipt.forward : receipt.backward).material_volume_m3, expected_packet_volume,
                4e-13 * expected_packet_volume);
            EXPECT_EQ((forward ? receipt.backward : receipt.forward).material_volume_m3, 0.);
        }
    for (std::size_t c = 0; c < result.state.cells.size(); ++c)
    {
        const auto& cell = result.state.cells[c];
        const bool donor = problem.mesh->cell_centroid(static_cast<LO>(c)).x < 1.;
        const double expected = donor ? expected_volume - expected_packet_volume : expected_packet_volume;
        EXPECT_NEAR(cell.advected_material_volume_m3, expected, 4e-13 * expected);
        EXPECT_EQ(cell.temperature_seed_K, reference_temperature);
        EXPECT_EQ(cell.prescribed_surface_tension_N_per_m, sigma);
        EXPECT_GT(cell.number, 0.);
    }
}

TEST(LowMachEqmomTransportTest, CapillaryTemperatureTrialsUseTheCurrentSurfaceTension)
{
    Problem p(cartesian({0., 1.}), {beta(.25, 1.), tail(1.)});
    check_ownership(*p.mesh, 1, 1);
    p.fields.surface_tension = std::make_shared<const SurfaceTensionLaw>(
        "linear-tension", 1, 1., 8., false, [](double t) { return SurfaceTensionPoint{.25 + t / 16., 1. / 16.}; });
    auto moments = p.blank();
    p.uniform(moments, 0, .25);
    p.atom(moments, 1, .125, 0.);
    for (std::size_t c = 0; c < p.fields.cells.size(); ++c)
    {
        p.set(c, moments);
        auto& cell = p.fields.cells[c];
        for (double seed : {1., 3.5})
        {
            cell.temperature_seed_K = seed;
            const auto recovered = recover_eqmom_cell(p.fields, cell);
            EXPECT_NEAR(recovered.temperature_K, reference_temperature, 128 * epsilon * reference_temperature);
            ASSERT_EQ(recovered.samples.size(), 5u);
            for (const auto& sample : recovered.samples)
            {
                // At the prescribed ideal-gas internal energy T = 2 and sigma = 3/8.
                const double target = sample.point.physical_mass_kg * reference_temperature;
                const double sphere = (4. / 3.) * std::numbers::pi * std::pow(sample.radius_m, 3);
                EXPECT_NEAR((pressure + .75 / sample.radius_m) * sphere, target, 4e-12 * target);
            }
        }
    }
}

TEST(LowMachEqmomTransportTest, CapillaryPacketsUseCurvatureAndRequireContinuousAdmission)
{
    Problem admitted(cartesian({0., 1., 2.}), {beta(.25, 1.), tail(1.)});
    check_ownership(*admitted.mesh, 2, 2);
    constexpr double sigma = .375;
    admitted.fields.surface_tension =
        std::make_shared<const SurfaceTensionLaw>(make_constant_surface_tension_law(sigma));
    auto moments = admitted.blank();
    admitted.uniform(moments, 0, .25);
    admitted.atom(moments, 1, .125, 0.);
    for (std::size_t c = 0; c < admitted.fields.cells.size(); ++c)
        admitted.set(c, moments);
    for (const LO face : admitted.carrier.owned_face_ids())
        admitted.flux_between(face, .25, [](const Vector& p) { return p.x < 1.; });
    for (const auto method : methods)
    {
        SCOPED_TRACE(static_cast<int>(method));
        const auto result = admitted.advance(method, .5);
        check_conservation(admitted, result);
        for (const auto& cell : result.state.cells)
        {
            const auto recovered = recover_eqmom_cell(result.state, cell);
            EXPECT_FALSE(recovered.samples.empty());
            for (const auto& sample : recovered.samples)
            {
                const double target = sample.point.physical_mass_kg * reference_temperature;
                const double sphere = 4. * std::numbers::pi * std::pow(sample.radius_m, 3) / 3.;
                const double pressure_radius_cubic = (pressure + 2. * sigma / sample.radius_m) * sphere;
                EXPECT_NEAR(pressure_radius_cubic, target, 4e-12 * target);
                EXPECT_NEAR(sample.volume_m3, sphere, 4e-12 * sphere);
                EXPECT_GT(sample.absolute_pressure_pa, pressure);
            }
        }
    }

    Problem near_zero(admitted.mesh, {beta(0., 1.), tail(1.)});
    near_zero.fields.surface_tension = admitted.fields.surface_tension;
    auto small = near_zero.blank();
    near_zero.uniform(small, 0, .25);
    const auto inversion = invert_eqmom_moments(*near_zero.fields.schema, small);
    const auto quad = build_eqmom_quadrature(*near_zero.fields.schema, small, inversion);
    const double radius_bound = 2. * sigma / (16. - pressure);
    const double mass_bound = 4. * std::numbers::pi * std::pow(radius_bound, 3) * (16. / reference_temperature) / 3.;
    ASSERT_FALSE(quad.points.empty());
    EXPECT_GT(quad.points.front().physical_mass_kg, mass_bound);
    for (std::size_t c = 0; c < near_zero.fields.cells.size(); ++c)
        near_zero.set(c, small);
    for (const LO face : near_zero.carrier.owned_face_ids())
        near_zero.flux_between(face, .125, [](const Vector& p) { return p.x < 1.; });
    EXPECT_ANY_THROW((void) near_zero.advance(Method::Kinetic, .25));
    near_zero.fields.domain.small_size_continuation_certified = true;
    const auto continued = near_zero.advance(Method::Kinetic, .25);
    check_conservation(near_zero, continued);
}

TEST(LowMachEqmomTransportTest, MatchedSpatialAndSizeAdvectionAcrossThreeSegmentations)
{
    const auto mesh = cartesian({0., 1., 2.});
    check_ownership(*mesh, 2, 2);
    const std::array layouts{std::vector{beta(0., 1., 2, 3), beta(1., 2., 2, 3)},
        std::vector{
            beta(0., .5, 1, 2), beta(.5, 1., 1, 2), beta(1., 1.25, 1, 2), beta(1.25, 1.5, 1, 2), beta(1.5, 2., 1, 2)},
        std::vector{beta(0., .5, 1, 2), beta(.5, 1., 1, 2), beta(1., 2., 2, 3)}};
    constexpr std::array names{"two_n2", "five_n1", "heterogeneous"};
    constexpr std::array expected_width{10u, 15u, 11u};
    constexpr std::array expected_samples{12u, 10u, 10u};
    constexpr double dt = .25, slope = .25, density_left = .25, density_right = .125;

    for (std::size_t i = 0; i < layouts.size(); ++i)
    {
        SCOPED_TRACE(names[i]);
        Problem problem(mesh, layouts[i]);
        const EqmomExpandedLayout layout(*problem.fields.schema);
        EXPECT_EQ(layout.total_moment_width, expected_width[i]);
        EXPECT_EQ(layout.max_quadrature_points, expected_samples[i]);
        for (std::size_t c = 0; c < problem.fields.cells.size(); ++c)
        {
            const bool left = mesh->cell_centroid(static_cast<LO>(c)).x < 1.;
            auto moments = problem.blank();
            for (std::size_t r = 0; r < layouts[i].size(); ++r)
            {
                const auto& spec = layouts[i][r];
                problem.uniform(
                    moments, r, (spec.upper_mass_kg - spec.lower_mass_kg) * (left ? density_left : density_right));
            }
            problem.set(c, moments);
        }
        unsigned long long calls = 0;
        EqmomKineticOptions kinetic;
        kinetic.slip = [&](const EqmomTransportSample& sample, const EqmomFamilyCellState&)
        {
            ++calls;
            return Vector{slope * sample.point.physical_mass_kg, 0., 0.};
        };
        kinetic.continuous_normal_speed_bound = [](std::size_t, const Vector& outward)
        { return outward.x > 0 ? (2. * slope * outward.x) : 0.; };
        const auto swept = problem.advance(Method::Kinetic, dt, kinetic);
        check_conservation(problem, swept);
        ASSERT_EQ(swept.substep_durations_s.size(), 1u);
        const auto active = reduce(*mesh, Teuchos::REDUCE_SUM, static_cast<int>(calls));
        const auto segments = problem.fields.schema->segments();

        // The same uniform NDF on [0,2] is transported by u(x)=x/4. For this
        // horizon all upstream strips at the internal face lie in the left
        // cell. Integrating the translated strips gives the exact cell-mean
        // solution for each size, with no numerical closure used below.
        double error = 0.;
        for (std::size_t c = 0; c < swept.state.cells.size(); ++c)
        {
            const bool left = mesh->cell_centroid(static_cast<LO>(c)).x < 1.;
            const auto& state = swept.state.cells[c];
            const auto integrated =
                eqmom_unpack_moments(*swept.state.schema, state.number, state.species_moles, state.shape);
            for (std::size_t r = 0; r < segments.size(); ++r)
            {
                const double lo = segments[r].lower_mass_kg;
                const double width = segments[r].upper_mass_kg - lo;
                const auto block = integrated.segment(*swept.state.schema, r);
                for (std::size_t k = 0; k < block.size(); ++k)
                {
                    const auto order = static_cast<double>(k);
                    const double native = (left ? density_left : density_right) / (order + 1.);
                    const double transfer = (dt * slope * density_left) * (lo / (order + 1.) + width / (order + 2.));
                    const double exact = width * (native + (left ? -transfer : transfer));
                    error = std::max(error, std::abs(block[k] - exact) / std::abs(exact));
                }
            }
        }
        const auto prefix = std::string(names[i]);
        const double maximum = reduce(*mesh, Teuchos::REDUCE_MAX, error);
        testing::Test::RecordProperty(prefix + "_moment_columns", static_cast<int>(layout.total_moment_width));
        testing::Test::RecordProperty(prefix + "_sample_capacity", static_cast<int>(layout.max_quadrature_points));
        testing::Test::RecordProperty(prefix + "_active_donor_samples", active);
        const auto record_error = [&](const char* name, double local)
        {
            const double global = reduce(*mesh, Teuchos::REDUCE_MAX, local);
            std::ostringstream format;
            format << std::setprecision(17) << global;
            testing::Test::RecordProperty(prefix + name, format.str());
            return global;
        };
        record_error("_one_step_relative_integration_error", maximum);
        EXPECT_EQ(active, static_cast<int>(2 * (i == 0 ? 6u : i == 1 ? 10u : 7u)));
        EXPECT_LT(maximum, 4e-12);

        const auto initial_budget = totals(*mesh, problem.fields);
        problem.fields = swept.state;
        for (int step = 1; step < 4; ++step)
            problem.fields = problem.advance(Method::Kinetic, dt, kinetic).state;
        check_block(totals(*mesh, problem.fields), initial_budget, initial_budget[0], 4e-12);
        double projection_error = 0., spatial_time_error = 0.;
        for (std::size_t c = 0; c < problem.fields.cells.size(); ++c)
        {
            const bool left = mesh->cell_centroid(static_cast<LO>(c)).x < 1.;
            const auto& state = problem.fields.cells[c];
            const auto integrated =
                eqmom_unpack_moments(*problem.fields.schema, state.number, state.species_moles, state.shape);
            for (std::size_t r = 0; r < segments.size(); ++r)
            {
                const double lo = segments[r].lower_mass_kg;
                const double width = segments[r].upper_mass_kg - lo;
                const auto block = integrated.segment(*problem.fields.schema, r);
                if (segments[r].primary_nodes == 1)
                {
                    std::array<double, 4> donor{};
                    for (std::size_t k = 0; k < 3; ++k)
                        donor[k] = density_left * width / static_cast<double>(k + 1);
                    for (int step = 0; step < 4; ++step)
                    {
                        // Independent three-moment closure: recover the next
                        // raw Beta moment from the local mean and variance.
                        const double mean = donor[1] / donor[0], second = donor[2] / donor[0];
                        const double shape = std::fma(-mean, mean, second) / (mean - second);
                        donor[3] = donor[2] * ((mean + 2. * shape) / (1. + 2. * shape));
                        for (std::size_t k = 0; k < 3; ++k)
                            donor[k] -= dt * slope * std::fma(lo, donor[k], width * donor[k + 1]);
                    }
                    for (std::size_t k = 0; k < 3; ++k)
                    {
                        const double closed_receiver =
                            ((density_left + density_right) * width) / static_cast<double>(k + 1) - donor[k];
                        const double projected = left ? donor[k] : closed_receiver;
                        EXPECT_NEAR(block[k], projected, 4e-12 * projected);
                    }
                }
                for (std::size_t k = 0; k < block.size(); ++k)
                {
                    const auto order = static_cast<double>(k);
                    const double native = (left ? density_left : density_right) / (order + 1.);
                    // Four applications of exact per-size FV upwinding multiply
                    // the left stock by (1-dt*u)^4. Integrate this polynomial
                    // analytically to separate closure and discretization errors.
                    constexpr std::array binomial{1., 4., 6., 4., 1.};
                    Sum remaining;
                    for (std::size_t j = 0; j < binomial.size(); ++j)
                        remaining += binomial[j] * std::pow(1. - dt * slope * lo, 4 - j) *
                                     std::pow(-dt * slope * width, j) / (order + j + 1.);
                    const double transfer = density_left * (1. / (order + 1.) - remaining.value());
                    const double discrete = width * (native + (left ? -transfer : transfer));
                    const double one_second_transfer =
                        4. * dt * slope * density_left * (lo / (order + 1.) + width / (order + 2.));
                    const double exact = width * (native + (left ? -one_second_transfer : one_second_transfer));
                    projection_error = std::max(projection_error, std::abs(block[k] - discrete) / std::abs(discrete));
                    spatial_time_error = std::max(spatial_time_error, std::abs(block[k] - exact) / std::abs(exact));
                }
            }
        }
        EXPECT_LT(record_error("_four_step_relative_projection_error", projection_error), i == 0 ? 2e-5 : 5e-5);
        EXPECT_LT(record_error("_four_step_relative_advection_error", spatial_time_error), .3);
    }
}

} // namespace
} // namespace SimpleFluid::Reacting::eqmom_transport_detail
