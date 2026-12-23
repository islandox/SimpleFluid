#include "solvers/unitTests/EqmomRestartV12Fixture.hh"
/** Independent public-ABI oracles for planar EQMOM, portable state, and collective reporting. */
#include "MoM/EqmomPopulationEvents.hh"
#include "geometry/mesh/MultiRegionMesh.hh"
#include "solvers/LowMachEqmom.hh"
#include "solvers/unitTests/EqmomRestartChainFixture.hh"
#include "solvers/unitTests/EqmomV3HandoffFixtures.hh"
#include "solvers/unitTests/QbmmRestartTestSupport.hh"
#include "utils/CompensatedSum.hh"
#include "utils/testing_environment.hh"

#include <Teuchos_CommHelpers.hpp>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <numbers>
#include <numeric>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

namespace SimpleFluid::Reacting
{
namespace
{
const auto environment = ::testing::AddGlobalTestEnvironment(new utils_test::KokkosEnvironment);
using LO = LowMachMixtureSolver::Pack::local_ordinal_type;
using Sum = detail::CompensatedSum<double>;
using Scheme = EqmomTransportScheme;

constexpr double p0 = 8., t0 = 2., cv = 2., e0 = -.125, sigma0 = .125, dt = .25;
constexpr double inf = std::numeric_limits<double>::infinity();
constexpr double relative_tolerance = 1e-11;
constexpr SpeciesId species = 47;
constexpr char population[] = "portable EQMOM gas";
constexpr std::array planar_schemes{
    Scheme::NativeImplicit, Scheme::KineticEuler, Scheme::RealizableLinearSSPRK2, Scheme::TvdMc};

template<class Value> Value reduce(const EqmomMesh& mesh, Teuchos::EReductionType operation, Value local)
{
    Value global{};
    Teuchos::reduceAll(*mesh.owned_cell_map()->getComm(), operation, 1, &local, &global);
    return global;
}

void check_ranks(const EqmomMesh& mesh, int columns)
{
    const int ranks = mesh.owned_cell_map()->getComm()->getSize();
    const char* expected = std::getenv("SIMPLEFLUID_EQMOM_E5_EXPECTED_RANKS");
    if (!expected)
        expected = std::getenv("SIMPLEFLUID_EQMOM_V13_RANKS");
    EXPECT_EQ(ranks, expected ? std::stoi(expected) : 1);
    const int empty = reduce(mesh, Teuchos::REDUCE_SUM, static_cast<int>(mesh.num_owned_cells() == 0));
    EXPECT_EQ(empty, std::max(0, ranks - columns));
    EXPECT_EQ(reduce(mesh, Teuchos::REDUCE_SUM, static_cast<int>(mesh.num_owned_cells())), columns);
    testing::Test::RecordProperty("actual_mpi_ranks", ranks);
    testing::Test::RecordProperty("empty_owners", empty);
}

std::shared_ptr<EqmomMesh> mesh_with_edges(ArrReal edges, bool transverse = false)
{
    const int ranks = Tpetra::getDefaultComm()->getSize();
    EqmomMesh::DistributionOptions distribution;
    distribution.allow_empty_partitions = true;
    std::array<std::size_t, 3> partitions{1, 1, static_cast<std::size_t>(ranks)};
    Vec3D<ArrReal> bounds{ArrReal{0., 1.}, ArrReal{0., 1.}, std::move(edges)};
    if (transverse)
    {
        std::swap(partitions[0], partitions[2]);
        std::swap(bounds[0], bounds[2]);
    }
    distribution.orthogonal_partitions = partitions;
    return std::make_shared<EqmomMesh>(std::make_shared<EqmomMesh::Cartesian>(std::move(bounds)), distribution);
}

EqmomSegmentSpec beta(double lower, double upper, std::uint32_t count = 1, std::uint32_t order = 3)
{
    return {lower, upper, EqmomKernelKind::Beta, count, order, 11};
}

EqmomSegmentSpec gamma(double lower)
{
    return {lower, inf, EqmomKernelKind::ShiftedGamma, 1, 4, 21};
}

std::shared_ptr<const SpeciesCatalog> catalog()
{
    return std::make_shared<const SpeciesCatalog>(
        std::vector<SpeciesDefinition>{{species, "G", 1., {{"G", 1.}}, {SpeciesPhase::Dispersed}}});
}

LowMachMixtureSolver::PhaseRoleDescriptor phase()
{
    return {LowMachMixtureSolver::PhaseRole::DispersedGas, population};
}

EqmomSolverBinding binding(const std::shared_ptr<const SpeciesCatalog>& species_catalog, bool capillary,
    std::vector<EqmomSegmentSpec> segments = {beta(1., 2.), beta(2., 4., 2, 5), gamma(4.)}, double scale = 1.,
    EqmomClosureVersions versions = {})
{
    const auto upper = std::isfinite(segments.back().upper_mass_kg) ? EqmomUpperBoundaryPolicy::FiniteOutletRequired
                                                                    : EqmomUpperBoundaryPolicy::Unbounded;
    const auto lower = segments.front().lower_mass_kg > 0 ? EqmomLowerBoundaryPolicy::ClosedPhysicalMinimum
                                                          : EqmomLowerBoundaryPolicy::OpenZero;
    EqmomSolverBinding value;
    value.schema =
        std::make_shared<const EqmomPopulationSchema>(species_catalog, species_catalog->fingerprint(), population,
            phase(), scale, std::vector<EqmomMassFraction>{{species, 1.}}, std::move(segments), lower, upper, versions);
    value.gas = make_ideal_gas_mixture(
        species_catalog, {{cv, t0, e0}}, {.25, 10., 1., 40.}, EnergyConvention::IncludesFormationEnergy, 1.);
    if (capillary)
        value.surface_tension = std::make_shared<const SurfaceTensionLaw>(
            make_constant_surface_tension_law(sigma0, "portable constant tension"));
    return value;
}

// Independent ideal-gas capillary volume: solve p*r^3 + 2*sigma*r^2 = 3*m*T/(4*pi).
double sphere_volume(double mass, double temperature, double pressure, double tension)
{
    constexpr double factor = 4. * std::numbers::pi / 3.;
    const double rhs = mass * temperature / factor;
    double lower = 0.;
    double upper = std::cbrt(rhs / pressure);
    for (int i = 0; i < 64; ++i)
    {
        const double radius = std::midpoint(lower, upper);
        if (radius * radius * std::fma(pressure, radius, 2. * tension) < rhs)
            lower = radius;
        else
            upper = radius;
    }
    const double radius = std::midpoint(lower, upper);
    return factor * radius * radius * radius;
}

struct Pivots
{
    std::array<double, 4> mass{1.5, 2., 3., 4.};
    std::array<double, 4> number{.25, .125, .125, .0625};
    double total_number() const { return std::accumulate(number.begin(), number.end(), 0.); }
    double total_mass() const
    {
        Sum sum;
        for (std::size_t i = 0; i < mass.size(); ++i)
            sum += number[i] * mass[i];
        return sum.value();
    }
    double volume(double temperature, double pressure, bool capillary) const
    {
        Sum sum;
        for (std::size_t i = 0; i < mass.size(); ++i)
            sum += number[i] * sphere_volume(mass[i], temperature, pressure, capillary ? sigma0 : 0.);
        return sum.value();
    }
    double area(double temperature, double pressure, bool capillary) const
    {
        Sum sum;
        for (std::size_t i = 0; i < mass.size(); ++i)
        {
            const double v = sphere_volume(mass[i], temperature, pressure, capillary ? sigma0 : 0.);
            const double r = std::cbrt(3. * v / (4. * std::numbers::pi));
            sum += number[i] * (4. * std::numbers::pi * r * r);
        }
        return sum.value();
    }
};

EqmomSolverCell initial_cell(const EqmomSolverBinding& family, double scale = 1., const Pivots& atoms = {})
{
    EqmomExpandedMoments moments{std::vector<double>(family.schema->total_moment_width())};
    for (std::size_t i = 0; i < atoms.mass.size(); ++i)
    {
        const auto r = family.schema->owning_segment(atoms.mass[i]).value();
        const auto& segment = family.schema->segments()[r];
        double y;
        if (segment.coordinate == EqmomCoordinateKind::PhysicalMass)
            y = (atoms.mass[i] - segment.lower_mass_kg) / family.schema->segment_physical_scale_kg(r);
        else
        {
            const double lower_root = std::cbrt(segment.lower_mass_kg);
            const double width = std::isfinite(segment.upper_mass_kg) ? std::cbrt(segment.upper_mass_kg) - lower_root
                                                                      : std::cbrt(family.schema->mass_scale_kg());
            y = (std::cbrt(atoms.mass[i]) - lower_root) / width;
        }
        double power = scale * atoms.number[i];
        for (double& value : moments.segment(*family.schema, r))
        {
            value += power;
            power *= y;
        }
    }
    EqmomSolverCell cell;
    cell.species_moles = {scale * atoms.total_mass()};
    cell.number = scale * atoms.total_number();
    cell.internal_energy_J = cell.species_moles[0] * e0;
    cell.shape = eqmom_pack_moments(*family.schema, cell.number, cell.species_moles, moments);
    cell.advected_material_volume_m3 = scale * atoms.volume(t0, p0, static_cast<bool>(family.surface_tension));
    cell.velocity = {0., 0., .25};
    cell.drift_velocity = EqmomVector{0., 0., .03125};
    cell.temperature_seed_K = t0;
    cell.carrier_pressure_pa = p0;
    return cell;
}

struct Fixture
{
    std::shared_ptr<EqmomMesh> mesh;
    std::shared_ptr<const SpeciesCatalog> species_catalog = catalog();
    EqmomSolverState state;
    EqmomFaceField carrier;

    Fixture(ArrReal edges, bool capillary, bool heterogeneous_cells = false)
        : Fixture(mesh_with_edges(std::move(edges)), capillary, heterogeneous_cells)
    {
    }

    Fixture(std::shared_ptr<EqmomMesh> mesh_, bool capillary, bool heterogeneous_cells = false)
        : mesh(std::move(mesh_)), state{binding(species_catalog, capillary)},
          carrier(mesh, 0., "EQMOM E5 prescribed carrier")
    {
        for (std::size_t c = 0; c < mesh->num_owned_cells(); ++c)
        {
            const double z = mesh->cell_centroid(static_cast<LO>(c)).z;
            state.cells.push_back(initial_cell(state.binding, heterogeneous_cells && z > 1. ? 2. : 1.));
        }
    }

    void flux(double old_surface, double target, double relative = 0.)
    {
        for (const auto face : carrier.owned_face_ids())
        {
            const auto area = mesh->face_area_vector(face);
            const double z = mesh->face_centroid(face).z;
            const double mesh_rate = (target - old_surface) * (z / old_surface) * area.z / dt;
            const double transport = mesh->is_interior_face(face) ? relative * area.z : 0.;
            carrier.set_owned_value(face, mesh_rate + transport);
        }
        carrier.sync_ghosts();
    }
};

void use_mixed_basis(Fixture& fixture)
{
    auto cubic = beta(0., 2., 2, 3);
    cubic.coordinate = EqmomCoordinateKind::CubeRootPhysicalMass;
    const bool capillary = static_cast<bool>(fixture.state.binding.surface_tension);
    fixture.state.binding = binding(fixture.species_catalog, capillary, {cubic, beta(2., 4., 2, 5), gamma(4.)});
    for (auto& cell : fixture.state.cells)
        cell = initial_cell(fixture.state.binding);
}

EqmomRestartBinding restart_binding(Scheme method, bool planar, bool supplied = false)
{
    return {method, supplied, dt, "ideal EOS for EQMOM E5", "prescribed finite-volume transport",
        planar ? "homothetic axial piston" : ""};
}

void near(double actual, double expected, double scale)
{
    EXPECT_NEAR(actual, expected, relative_tolerance * std::abs(scale));
}

std::vector<double> expanded(const EqmomSolverState& state, const EqmomSolverCell& cell)
{
    return eqmom_unpack_moments(*state.binding.schema, cell.number, cell.species_moles, cell.shape).moments;
}

void compare_state(const EqmomSolverState& a, const EqmomSolverState& b)
{
    ASSERT_EQ(a.cells.size(), b.cells.size());
    EXPECT_EQ(a.binding.schema->fingerprint(), b.binding.schema->fingerprint());
    EXPECT_EQ(a.step, b.step);
    near(a.time_s, b.time_s, dt);
    for (std::size_t i = 0; i < a.cells.size(); ++i)
    {
        SCOPED_TRACE(i);
        const auto& lhs = a.cells[i];
        const auto& rhs = b.cells[i];
        const auto j = expanded(a, lhs), k = expanded(b, rhs);
        ASSERT_EQ(j.size(), k.size());
        for (std::size_t q = 0; q < j.size(); ++q)
            near(j[q], k[q], rhs.number);
        near(lhs.number, rhs.number, rhs.number);
        near(lhs.species_moles.at(0), rhs.species_moles.at(0), rhs.species_moles.at(0));
        near(lhs.internal_energy_J, rhs.internal_energy_J, rhs.species_moles.at(0) * cv * t0);
        near(lhs.advected_material_volume_m3, rhs.advected_material_volume_m3, rhs.advected_material_volume_m3);
        near(lhs.temperature_seed_K, rhs.temperature_seed_K, t0);
        near(lhs.carrier_pressure_pa, rhs.carrier_pressure_pa, p0);
        EXPECT_EQ(lhs.drift_velocity.has_value(), rhs.drift_velocity.has_value());
        for (std::size_t axis = 0; axis < 3; ++axis)
        {
            near(lhs.velocity.component(axis), rhs.velocity.component(axis),
                std::hypot(rhs.velocity.x, rhs.velocity.y, rhs.velocity.z));
            if (lhs.drift_velocity && rhs.drift_velocity)
                near(lhs.drift_velocity->component(axis), rhs.drift_velocity->component(axis),
                    std::hypot(rhs.drift_velocity->x, rhs.drift_velocity->y, rhs.drift_velocity->z));
        }
    }
}

void compare_receipts(const EqmomAdvancementResult& a, const EqmomAdvancementResult& b)
{
    ASSERT_EQ(a.owned_faces.size(), b.owned_faces.size());
    for (std::size_t f = 0; f < a.owned_faces.size(); ++f)
    {
        const auto check = [](const EqmomSolverPacket& x, const EqmomSolverPacket& y)
        {
            near(x.mass_kg, y.mass_kg, std::max(x.mass_kg, y.mass_kg));
            near(x.material_volume_m3, y.material_volume_m3, std::max(x.material_volume_m3, y.material_volume_m3));
            near(x.internal_energy_J, y.internal_energy_J, cv * t0 * y.mass_kg);
            for (std::size_t axis = 0; axis < 3; ++axis)
            {
                near(x.momentum[axis], y.momentum[axis], y.mass_kg);
                near(x.drift_momentum[axis], y.drift_momentum[axis], y.mass_kg);
            }
            ASSERT_EQ(x.moments.moments.size(), y.moments.moments.size());
            for (std::size_t k = 0; k < x.moments.moments.size(); ++k)
                near(x.moments.moments[k], y.moments.moments[k], y.mass_kg);
        };
        check(a.owned_faces[f].forward, b.owned_faces[f].forward);
        check(a.owned_faces[f].backward, b.owned_faces[f].backward);
    }
}

TEST(LowMachEqmomPlanarALEAndRestartTest, PrescribedPistonMatchesIndependentAdiabaticWork)
{
    for (const bool mixed : {false, true})
    {
        SCOPED_TRACE(mixed);
        for (const bool capillary : {false, true})
            for (const auto scheme : planar_schemes)
                for (const double ratio : {.875, 1.125})
                {
                    SCOPED_TRACE(capillary);
                    SCOPED_TRACE(static_cast<unsigned>(scheme));
                    SCOPED_TRACE(ratio);
                    Fixture f({0., 1.}, capillary);
                    if (mixed)
                        use_mixed_basis(f);
                    check_ranks(*f.mesh, 1);
                    EqmomPlanarMotion motion(f.mesh);
                    const Pivots atoms;
                    const double old_volume = atoms.volume(t0, p0, capillary);
                    const double target_volume = ratio * old_volume;
                    const double volume_change = target_volume - old_volume;
                    const auto work_temperature = [&](double p)
                    { return t0 - p * volume_change / (cv * atoms.total_mass()); };
                    double low = 4., high = 16.;
                    for (int i = 0; i < 64; ++i)
                    {
                        const double p = std::midpoint(low, high);
                        if (atoms.volume(work_temperature(p), p, capillary) > target_volume)
                            low = p;
                        else
                            high = p;
                    }
                    const double pressure = std::midpoint(low, high);
                    std::vector<double> prescribed_pressure(f.state.cells.size(), pressure);
                    EqmomSolverOptions opts;
                    opts.scheme = scheme;
                    opts.planar_carrier_pressures_pa = prescribed_pressure;
                    f.flux(1., ratio);
                    const auto result = advance_eqmom_planar_ale(f.carrier, f.state, motion, ratio, dt, opts);
                    EXPECT_FALSE(motion.has_active_trial());
                    near(motion.snapshot().surface_elevation(), ratio, ratio);
                    const auto report = report_eqmom_state(*f.mesh, result.state);
                    near(report.number, atoms.total_number(), atoms.total_number());
                    near(report.eos_volume_m3, target_volume, old_volume);
                    near(report.advected_material_volume_m3, old_volume, old_volume);
                    ASSERT_EQ(result.mechanical_work_J.size(), result.state.cells.size());
                    for (std::size_t c = 0; c < result.state.cells.size(); ++c)
                    {
                        const auto cell = static_cast<LO>(c);
                        near(f.mesh->cell_volume(cell), ratio, ratio);
                        Sum mesh_sweeps;
                        for (const auto face : f.mesh->faces(cell))
                            mesh_sweeps +=
                                (f.mesh->owner_cell(face) == cell ? 1. : -1.) * motion.face_mesh_fluxes()[face];
                        near(dt * mesh_sweeps.value(), ratio - 1., ratio);
                        near(result.state.cells[c].temperature_seed_K, work_temperature(pressure), t0);
                        near(result.mechanical_work_J[c], -pressure * volume_change, pressure * old_volume);
                        near(result.state.cells[c].internal_energy_J - f.state.cells[c].internal_energy_J,
                            -pressure * volume_change, pressure * old_volume);
                    }
                    if (scheme != Scheme::NativeImplicit)
                        EXPECT_EQ(result.euler_stages, scheme == Scheme::KineticEuler ? 1u : 2u);
                    for (const auto& packet : result.owned_faces)
                    {
                        near(packet.forward.mass_kg, 0., atoms.total_mass());
                        near(packet.backward.mass_kg, 0., atoms.total_mass());
                    }

                    const double accepted_temperature = work_temperature(pressure);
                    const auto reverse_temperature = [&](double p)
                    { return accepted_temperature + p * volume_change / (cv * atoms.total_mass()); };
                    low = 4.;
                    high = 16.;
                    for (int i = 0; i < 64; ++i)
                    {
                        const double p = std::midpoint(low, high);
                        if (atoms.volume(reverse_temperature(p), p, capillary) > old_volume)
                            low = p;
                        else
                            high = p;
                    }
                    const double reverse_pressure = std::midpoint(low, high);
                    std::ranges::fill(prescribed_pressure, reverse_pressure);
                    f.flux(ratio, 1.);
                    const auto reversed = advance_eqmom_planar_ale(f.carrier, result.state, motion, 1., dt, opts);
                    const auto reversed_report = report_eqmom_state(*f.mesh, reversed.state);
                    near(reversed_report.eos_volume_m3, old_volume, old_volume);
                    near(reversed_report.advected_material_volume_m3, target_volume, old_volume);
                    for (std::size_t c = 0; c < reversed.state.cells.size(); ++c)
                    {
                        near(reversed.state.cells[c].temperature_seed_K, reverse_temperature(reverse_pressure), t0);
                        near(reversed.state.cells[c].carrier_pressure_pa, reverse_pressure, p0);
                        near(reversed.mechanical_work_J[c], reverse_pressure * volume_change, p0 * old_volume);
                    }
                }
    }
}

TEST(LowMachEqmomPlanarALEAndRestartTest, AxialPlanarMeshesConserveGclAndCanonicalTransport)
{
    constexpr double target = 2.25, relative = .125;
    for (int kind = 0; kind < 3; ++kind)
        for (const auto scheme : {Scheme::NativeImplicit, Scheme::RealizableLinearSSPRK2})
        {
            SCOPED_TRACE(kind);
            SCOPED_TRACE(static_cast<unsigned>(scheme));
            EqmomMesh::DistributionOptions distribution;
            distribution.allow_empty_partitions = true;
            std::shared_ptr<EqmomMesh> mesh;
            if (kind == 0)
                mesh = std::make_shared<EqmomMesh>(std::make_shared<EqmomMesh::Cylindrical>(Vec3D<ArrReal>{
                                                       ArrReal{1., 2.}, ArrReal{0., 1.}, ArrReal{0., 1., 2.}}),
                    distribution);
            else if (kind == 1)
                mesh = std::make_shared<EqmomMesh>(
                    std::make_shared<EqmomMesh::SemiStructured>(
                        Arr<EqmomMesh::SemiStructured::Vec3>{{0., 0., 0.}, {1., 0., 0.}, {1., 1., 0.}, {0., 1., 0.}},
                        Arr<Arr<unsigned>>{{0, 1, 2, 3}}, ArrReal{0., 1., 2.}),
                    distribution);
            else
            {
                const auto child = std::make_shared<EqmomMesh::Cartesian>(
                    Vec3D<ArrReal>{ArrReal{0., 1.}, ArrReal{0., 1.}, ArrReal{0., 1., 2.}});
                const auto composite = std::make_shared<EqmomMesh::MultiRegion>(
                    std::vector<EqmomMesh::MultiRegion::Region>{Meshes::native_region("column", child)},
                    std::vector<EqmomMesh::MultiRegion::Interface>{});
                mesh = std::make_shared<EqmomMesh>(composite, distribution);
            }
            Fixture f(mesh, false);
            check_ranks(*mesh, 2);
            EqmomPlanarMotion motion(mesh);
            f.flux(2., target, relative);
            EqmomSolverOptions opts;
            opts.scheme = scheme;
            const auto moved = advance_eqmom_planar_ale(f.carrier, f.state, motion, target, dt, opts);
            const double old_volume = kind == 0 ? 1.5 : 1.;
            const Pivots atoms;
            for (std::size_t c = 0; c < mesh->num_owned_cells(); ++c)
            {
                const auto cell = static_cast<LO>(c);
                near(mesh->cell_volume(cell), old_volume * target / 2., old_volume);
                Sum swept;
                for (const auto face : mesh->faces(cell))
                    swept += (mesh->owner_cell(face) == cell ? 1. : -1.) * motion.face_mesh_fluxes()[face];
                near(dt * swept.value(), old_volume * (target / 2. - 1.), old_volume);
            }
            Sum mass;
            for (std::size_t i = 0; i < moved.owned_faces.size(); ++i)
            {
                mass += moved.owned_faces[i].forward.mass_kg;
                mass += moved.owned_faces[i].backward.mass_kg;
            }
            const double fraction = scheme == Scheme::NativeImplicit ? dt * relative / (target / 2. + dt * relative)
                                                                     : .5 * dt * relative * (1. + 2. / target);
            near(reduce(*mesh, Teuchos::REDUCE_SUM, mass.value()), fraction * atoms.total_mass(), atoms.total_mass());
            const auto report = report_eqmom_state(*mesh, moved.state);
            near(report.advected_material_volume_m3, 2. * atoms.volume(t0, p0, false), atoms.volume(t0, p0, false));
        }
}

TEST(LowMachEqmomPlanarALEAndRestartTest, KineticTransportsAcrossTheCylindricalAzimuthalSeam)
{
    constexpr double pi = std::numbers::pi;
    constexpr double rate = .125, old_bulk_volume = 1.5 * pi;
    EqmomMesh::DistributionOptions distribution;
    distribution.allow_empty_partitions = true;
    const auto mesh = std::make_shared<EqmomMesh>(std::make_shared<EqmomMesh::Cylindrical>(
        Vec3D<ArrReal>{ArrReal{1., 2.}, ArrReal{0., pi, 2. * pi}, ArrReal{0., 1.}}), distribution);
    Fixture f(mesh, false);
    check_ranks(*mesh, 2);
    EqmomPlanarMotion motion(mesh);
    int local_seams = 0;
    for (const auto face : f.carrier.owned_face_ids())
    {
        const bool seam = mesh->is_interior_face(face) && mesh->face_centroid(face).x > 0.;
        f.carrier.set_owned_value(face, seam ? rate : 0.);
        local_seams += static_cast<int>(seam);
    }
    ASSERT_EQ(reduce(*mesh, Teuchos::REDUCE_SUM, local_seams), 1);
    f.carrier.sync_ghosts();
    const auto moved = advance_eqmom_planar_ale(f.carrier, f.state, motion, 1., dt,
        {.scheme = Scheme::KineticEuler});
    Sum forward, backward;
    for (const auto& face : moved.owned_faces)
    {
        forward += face.forward.mass_kg;
        backward += face.backward.mass_kg;
    }
    const double mass = Pivots{}.total_mass();
    near(reduce(*mesh, Teuchos::REDUCE_SUM, forward.value()), dt * rate / old_bulk_volume * mass, mass);
    near(reduce(*mesh, Teuchos::REDUCE_SUM, backward.value()), 0., mass);
    near(report_eqmom_state(*mesh, moved.state).mass_kg, 2. * mass, mass);
}

TEST(LowMachEqmomPlanarALEAndRestartTest, LinearUsesHalfWeightedPacketsAtMovingStageVolumes)
{
    Fixture f({0., 1., 2.}, false);
    check_ranks(*f.mesh, 2);
    EqmomPlanarMotion motion(f.mesh);
    constexpr double target = 2.25, relative = .25;
    f.flux(2., target, relative);
    EqmomSolverOptions opts;
    opts.scheme = Scheme::RealizableLinearSSPRK2;
    const auto result = advance_eqmom_planar_ale(f.carrier, f.state, motion, target, dt, opts);
    EXPECT_EQ(result.euler_stages, 2u);
    // The sole internal trace is the arithmetic average of equal-width cells.
    // Euler redistribution preserves their summed extensive donor stocks, so
    // the second trace differs by exactly the affine volume ratio.
    const Pivots atoms;
    const double weight = .5 * dt * relative * (1. + 2. / target);
    int faces = 0;
    for (const auto face : f.carrier.owned_face_ids())
    {
        if (!f.mesh->is_interior_face(face))
            continue;
        ++faces;
        const auto& receipt = result.owned_faces.at(f.carrier.owned_row(face));
        const bool forward = f.mesh->face_area_vector(face).z > 0;
        const auto& packet = forward ? receipt.forward : receipt.backward;
        near(packet.mass_kg, weight * atoms.total_mass(), atoms.total_mass());
        near(packet.material_volume_m3, weight * atoms.volume(t0, p0, false), atoms.volume(t0, p0, false));
        for (std::size_t r = 0; r < f.state.binding.schema->segments().size(); ++r)
        {
            double count = 0.;
            for (std::size_t k = 0; k < atoms.mass.size(); ++k)
                if (f.state.binding.schema->owning_segment(atoms.mass[k]) == r)
                    count += atoms.number[k];
            near(packet.moments.segment(*f.state.binding.schema, r)[0], weight * count, atoms.total_number());
        }
    }
    EXPECT_EQ(reduce(*f.mesh, Teuchos::REDUCE_SUM, faces), 1);
    const auto report = report_eqmom_state(*f.mesh, result.state);
    near(report.advected_material_volume_m3, 2. * atoms.volume(t0, p0, false), atoms.volume(t0, p0, false));
}

TEST(LowMachEqmomPlanarALEAndRestartTest, FixedLinearUsesDistanceWeightedDriftToReverseTheCarrierDonor)
{
    for (const auto scheme : {Scheme::RealizableLinearSSPRK2, Scheme::TvdMc})
    {
        SCOPED_TRACE(static_cast<unsigned>(scheme));
        Fixture f({0., 1., 3., 4.}, false);
        check_ranks(*f.mesh, 3);
        const Pivots atoms;
        const double mass = atoms.total_mass(), volume = atoms.volume(t0, p0, false);
        for (std::size_t c = 0; c < f.state.cells.size(); ++c)
        {
            const bool center = f.mesh->cell_centroid(static_cast<LO>(c)).z == 2.;
            f.state.cells[c] = initial_cell(f.state.binding, center ? 2. : 1.);
            f.state.cells[c].drift_velocity = EqmomVector{0., 0., center ? .75 : 0.};
        }
        f.flux(4., 4., -.125);
        const EqmomSolverOptions options{.scheme = scheme, .use_supplied_drift = true};
        const auto moved = advance_eqmom_fixed(f.carrier, f.state, dt, options);
        const auto shared = advance_eqmom_fixed(f.carrier, f.state, dt, {.scheme = scheme});
        // The central velocity has weight 1/3 on each face. It adds 1/4
        // to the negative carrier rate, so transport proceeds toward +z.
        constexpr double beta = dt * .125;
        EXPECT_EQ(moved.euler_stages, 2u);
        near(moved.maximum_cfl, beta, beta);
        // The left donor is the stage-two minimum. MC keeps its retained
        // density inside the one-ring bounds, which pins its outgoing trace.
        const double left_fraction = beta * (1. - beta / (scheme == Scheme::TvdMc ? 2. : 3.));
        const double right_fraction = beta * (1. + beta / 3.);
        const auto check_receipt = [&](const EqmomSolverPacket& packet, double fraction, double slip)
        {
            near(packet.mass_kg, fraction * mass, mass);
            near(packet.internal_energy_J, fraction * mass * e0, mass);
            near(packet.material_volume_m3, fraction * volume, volume);
            near(packet.momentum[2], fraction * mass * (.25 + slip), mass);
            near(packet.drift_momentum[2], fraction * mass * slip, mass);
        };
        for (const auto face : f.carrier.owned_face_ids())
        {
            const auto row = f.carrier.owned_row(face);
            const auto& receipt = moved.owned_faces[row];
            if (!f.mesh->is_interior_face(face))
            {
                EXPECT_EQ(receipt.forward.mass_kg, 0.);
                EXPECT_EQ(receipt.backward.mass_kg, 0.);
                continue;
            }
            const bool left = f.mesh->face_centroid(face).z == 1.;
            const bool forward = f.mesh->face_area_vector(face).z > 0.;
            check_receipt(
                forward ? receipt.forward : receipt.backward, left ? left_fraction : right_fraction, left ? 0. : .75);
            EXPECT_EQ((forward ? receipt.backward : receipt.forward).mass_kg, 0.);
            const auto& shared_receipt = shared.owned_faces[row];
            const auto& carrier_donor = forward ? shared_receipt.backward : shared_receipt.forward;
            EXPECT_GT(carrier_donor.mass_kg, 0.);
            EXPECT_EQ(carrier_donor.drift_momentum[2], 0.);
            near(carrier_donor.momentum[2], .25 * carrier_donor.mass_kg, mass);
        }
        for (std::size_t c = 0; c < moved.state.cells.size(); ++c)
        {
            const double z = f.mesh->cell_centroid(static_cast<LO>(c)).z;
            const double scale =
                z < 1. ? 1. - left_fraction : (z > 3. ? 1. + right_fraction : 2. + left_fraction - right_fraction);
            near(moved.state.cells[c].species_moles[0], scale * mass, mass);
            near(moved.state.cells[c].advected_material_volume_m3, scale * volume, volume);
        }

        auto vacant_donors = f.state;
        for (std::size_t c = 0; c < vacant_donors.cells.size(); ++c)
            if (f.mesh->cell_centroid(static_cast<LO>(c)).z < 3.)
            {
                const auto drift = vacant_donors.cells[c].drift_velocity;
                vacant_donors.cells[c] = initial_cell(f.state.binding, 0.);
                vacant_donors.cells[c].drift_velocity = drift;
            }
        const auto unchanged = advance_eqmom_fixed(f.carrier, vacant_donors, dt, options);
        for (const auto& face : unchanged.owned_faces)
            for (const auto* packet : {&face.forward, &face.backward})
            {
                EXPECT_EQ(packet->mass_kg, 0.);
                EXPECT_EQ(packet->internal_energy_J, 0.);
                EXPECT_EQ(packet->material_volume_m3, 0.);
            }
    }
}

TEST(LowMachEqmomPlanarALEAndRestartTest, PlanarLinearDriftCanReverseBetweenStagesAndRestart)
{
    constexpr double target = 1.5, pressure = 10., relative = -.625;
    constexpr double rate = .125, beta = dt * rate;
    const Pivots atoms;
    const double mass = atoms.total_mass(), material_volume = atoms.volume(t0, p0, false);
    for (const auto scheme : {Scheme::RealizableLinearSSPRK2, Scheme::TvdMc})
    {
        SCOPED_TRACE(static_cast<unsigned>(scheme));
        Fixture live(mesh_with_edges({0., 1., 2., 3.}, true), false);
        check_ranks(*live.mesh, 3);
        EqmomPlanarMotion motion(live.mesh);
        const auto set_flux = [](Fixture& f, double old_surface, double new_surface)
        {
            f.flux(old_surface, new_surface);
            for (const auto face : f.carrier.owned_face_ids())
                if (f.mesh->is_interior_face(face))
                    f.carrier.set_owned_value(face, std::copysign(1., f.mesh->face_area_vector(face).x) * relative);
            f.carrier.sync_ghosts();
        };
        for (std::size_t c = 0; c < live.state.cells.size(); ++c)
        {
            auto& cell = live.state.cells[c];
            cell.velocity.x = -.25;
            const bool center = live.mesh->cell_centroid(static_cast<LO>(c)).x == 1.5;
            cell.drift_velocity = EqmomVector{center ? 1. : 0., 0., 0.};
        }
        set_flux(live, 1., target);
        const std::vector<double> pressures(live.state.cells.size(), pressure);
        const EqmomSolverOptions options{
            .scheme = scheme, .use_supplied_drift = true, .planar_carrier_pressures_pa = pressures};
        const auto moved = advance_eqmom_planar_ale(live.carrier, live.state, motion, target, dt, options);
        EXPECT_EQ(moved.euler_stages, 2u);
        near(moved.maximum_cfl, beta, beta);
        // The transverse face area increases from 1 to 1.5. The family rate
        // along +x is -1/8 at the first stage and +1/8 at the second stage.
        // The stage-two densities fit the linear profile (1+beta, 1, 1-beta)/1.5.
        // The left donor is now the maximum, so the MC retained-density bound
        // pins its outgoing trace at the stage center.
        const double backward = .5 * beta;
        const double left_forward = .5 * beta * (1. + (scheme == Scheme::TvdMc ? beta : .5 * beta)) / target;
        const double right_forward = .5 * beta * (1. - .5 * beta) / target;
        const auto check_receipt = [&](const EqmomSolverPacket& packet, double fraction, double slip)
        {
            near(packet.mass_kg, fraction * mass, mass);
            near(packet.internal_energy_J, fraction * mass * e0, mass);
            near(packet.material_volume_m3, fraction * material_volume, material_volume);
            near(packet.momentum[0], fraction * mass * (-.25 + slip), mass);
            near(packet.drift_momentum[0], fraction * mass * slip, mass);
        };
        for (const auto face : live.carrier.owned_face_ids())
        {
            const auto& receipt = moved.owned_faces[live.carrier.owned_row(face)];
            if (!live.mesh->is_interior_face(face))
            {
                EXPECT_EQ(receipt.forward.mass_kg, 0.);
                EXPECT_EQ(receipt.backward.mass_kg, 0.);
                continue;
            }
            const bool left = live.mesh->face_centroid(face).x == 1.;
            const bool forward = live.mesh->face_area_vector(face).x > 0.;
            check_receipt(
                forward ? receipt.forward : receipt.backward, left ? left_forward : right_forward, left ? 0. : 1.);
            check_receipt(forward ? receipt.backward : receipt.forward, backward, left ? 1. : 0.);
        }
        const double temperature = (cv * t0 + pressure * t0 / p0) / (cv + 1.);
        for (std::size_t c = 0; c < moved.state.cells.size(); ++c)
        {
            const double x = live.mesh->cell_centroid(static_cast<LO>(c)).x;
            const double scale = x < 1. ? 1. + backward - left_forward
                                        : (x > 2. ? 1. - backward + right_forward : 1. + left_forward - right_forward);
            const auto& cell = moved.state.cells[c];
            near(cell.species_moles[0], scale * mass, mass);
            near(cell.advected_material_volume_m3, scale * material_volume, material_volume);
            near(cell.temperature_seed_K, temperature, t0);
            near(moved.mechanical_work_J[c], scale * mass * cv * (temperature - t0), mass * cv * t0);
        }

        const auto format = restart_binding(scheme, true, true);
        const auto bytes = serialize_eqmom_restart(*live.mesh, moved.state, format, &motion);
        Fixture restored(mesh_with_edges({0., 1., 2., 3.}, true), false);
        EqmomPlanarMotion restored_motion(restored.mesh);
        EXPECT_ANY_THROW(restore_eqmom_restart(
            *restored.mesh, bytes, restored.state, restart_binding(scheme, true), &restored_motion));
        restore_eqmom_restart(*restored.mesh, bytes, restored.state, format, &restored_motion);
        compare_state(moved.state, restored.state);
        set_flux(live, target, target);
        set_flux(restored, target, target);
        const auto a = advance_eqmom_planar_ale(live.carrier, moved.state, motion, target, dt, options);
        const auto b = advance_eqmom_planar_ale(restored.carrier, restored.state, restored_motion, target, dt, options);
        compare_state(a.state, b.state);
        compare_receipts(a, b);
    }
}

TEST(LowMachEqmomPlanarALEAndRestartTest, LinearSuppliedDriftKeepsWallsClosedAndRejectsNormalMovingSlip)
{
    Fixture f({0., 1., 2.}, false);
    check_ranks(*f.mesh, 2);
    const EqmomSolverOptions options{.scheme = Scheme::RealizableLinearSSPRK2, .use_supplied_drift = true};
    const auto fixed = advance_eqmom_fixed(f.carrier, f.state, dt, options);
    for (const auto face : f.carrier.owned_face_ids())
        if (f.mesh->is_geometry_exterior_face(face))
        {
            const auto& receipt = fixed.owned_faces[f.carrier.owned_row(face)];
            EXPECT_EQ(receipt.forward.mass_kg, 0.);
            EXPECT_EQ(receipt.backward.mass_kg, 0.);
        }
    if (!f.state.cells.empty())
        f.state.cells.front().drift_velocity.reset();
    EXPECT_ANY_THROW((void) advance_eqmom_fixed(f.carrier, f.state, dt, options));

    EqmomPlanarMotion motion(f.mesh);
    const auto epoch = f.mesh->geometry_epoch();
    for (auto& cell : f.state.cells)
        cell.drift_velocity = EqmomVector{0., 0., .03125};
    f.flux(2., 2.25);
    EXPECT_ANY_THROW((void) advance_eqmom_planar_ale(f.carrier, f.state, motion, 2.25, dt, options));
    EXPECT_EQ(f.mesh->geometry_epoch(), epoch);
    EXPECT_FALSE(motion.has_active_trial());
    near(motion.snapshot().surface_elevation(), 2., 2.);
}

void set_top_donor(Fixture& f, double speed)
{
    for (std::size_t c = 0; c < f.state.cells.size(); ++c)
    {
        const bool top = f.mesh->cell_centroid(static_cast<LO>(c)).z > 1.;
        f.state.cells[c].drift_velocity = EqmomVector{0., 0., top ? speed : 0.};
        f.state.cells[c].velocity = {-.5, .25, -.75};
    }
}

bool is_upper_cap(const Fixture& f, LO face, double surface)
{
    return f.mesh->is_geometry_exterior_face(face) && f.mesh->face_centroid(face).z == surface;
}

void check_top_rows(const Fixture& f, const EqmomPlanarEscapeResult& result, double surface)
{
    std::vector<std::size_t> expected;
    for (const auto face : f.carrier.owned_face_ids())
        if (is_upper_cap(f, face, surface))
            expected.push_back(f.carrier.owned_row(face));
    EXPECT_EQ(reduce(*f.mesh, Teuchos::REDUCE_SUM, static_cast<int>(result.top_face_rows.size())), 1);
    std::ranges::sort(expected);
    auto actual = result.top_face_rows;
    std::ranges::sort(actual);
    EXPECT_EQ(actual, expected);
}

void check_zero_packet(const EqmomSolverPacket& packet, const EqmomPopulationSchema& schema)
{
    EXPECT_EQ(packet.mass_kg, 0.);
    EXPECT_EQ(packet.internal_energy_J, 0.);
    EXPECT_EQ(packet.material_volume_m3, 0.);
    EXPECT_EQ(packet.momentum, (std::array<double, 3>{}));
    EXPECT_EQ(packet.drift_momentum, (std::array<double, 3>{}));
    EXPECT_EQ(packet.species_moles, (std::vector<double>{0.}));
    EXPECT_EQ(packet.moments.moments, std::vector<double>(schema.total_moment_width()));
}

std::vector<double> pivot_moments(const EqmomPopulationSchema& schema, double scale)
{
    const Pivots atoms;
    std::vector<double> expected;
    for (const auto& segment : schema.segments())
        for (std::uint32_t order = 0; order <= 2 * segment.primary_nodes; ++order)
        {
            const bool cubic = segment.coordinate == EqmomCoordinateKind::CubeRootPhysicalMass;
            const double origin = cubic ? std::cbrt(segment.lower_mass_kg) : segment.lower_mass_kg;
            const double width = std::isfinite(segment.upper_mass_kg)
                                     ? (cubic ? std::cbrt(segment.upper_mass_kg) : segment.upper_mass_kg) - origin
                                     : (cubic ? std::cbrt(schema.mass_scale_kg()) : schema.mass_scale_kg());
            double moment = 0.;
            for (std::size_t k = 0; k < atoms.mass.size(); ++k)
                if (atoms.mass[k] >= segment.lower_mass_kg && atoms.mass[k] < segment.upper_mass_kg)
                {
                    const double position = cubic ? std::cbrt(atoms.mass[k]) : atoms.mass[k];
                    moment += atoms.number[k] * std::pow((position - origin) / width, order);
                }
            expected.push_back(scale * moment);
        }
    return expected;
}

TEST(LowMachEqmomPlanarALEAndRestartTest, PlanarEscapeUsesStageCenterStocksAndContinuesAfterRestart)
{
    constexpr double target = 2.25, drift = .5, pressure = 6.;
    constexpr double first = dt * drift, second = first / (target / 2.);
    constexpr double escaped_fraction = .5 * (first + (1. - first) * second);
    // At p = 6, E(T) + p V(T) equals E(T0) + p V(T0, p0) for the retained stock.
    constexpr double temperature = (cv * t0 + pressure * t0 / p0) / (cv + 1.);
    const Pivots atoms;
    const double mass = atoms.total_mass(), volume = mass * t0 / p0;
    for (const auto scheme : {Scheme::RealizableLinearSSPRK2, Scheme::TvdMc})
    {
        SCOPED_TRACE(static_cast<unsigned>(scheme));
        Fixture live({0., 1., 2.}, false, true);
        check_ranks(*live.mesh, 2);
        set_top_donor(live, drift);
        EqmomPlanarMotion motion(live.mesh);
        const EqmomSolverState accepted = live.state;
        const std::vector<double> pressures(live.state.cells.size(), pressure);
        const EqmomSolverOptions options{
            .scheme = scheme, .use_supplied_drift = true, .planar_carrier_pressures_pa = pressures};
        // Equal-width cells give half the supplied top drift at the sole interior face.
        live.flux(2., target, -.5 * drift);
        const auto result =
            advance_eqmom_planar_ale_with_escape(live.carrier, live.state, motion, target, dt, "zmax", options);
        const auto& advance = result.advance;
        check_top_rows(live, result, target);
        compare_state(live.state, accepted);
        EXPECT_FALSE(motion.has_active_trial());
        EXPECT_EQ(motion.snapshot().surface_elevation(), target);
        EXPECT_EQ(advance.state.step, 1u);
        EXPECT_EQ(advance.state.time_s, dt);
        EXPECT_EQ(advance.euler_stages, 2u);
        EXPECT_EQ(advance.substep_durations_s, (std::vector<double>{dt}));
        near(advance.maximum_cfl, first, first);

        const auto& schema = *advance.state.binding.schema;
        const auto expected_packet_moments = pivot_moments(schema, 2. * escaped_fraction);
        for (const auto face : live.carrier.owned_face_ids())
        {
            const auto& receipt = advance.owned_faces.at(live.carrier.owned_row(face));
            check_zero_packet(receipt.backward, schema);
            if (!is_upper_cap(live, face, target))
            {
                check_zero_packet(receipt.forward, schema);
                continue;
            }
            const auto& packet = receipt.forward;
            const double escaped_mass = 2. * escaped_fraction * mass;
            near(packet.mass_kg, escaped_mass, mass);
            near(packet.species_moles.at(0), escaped_mass, mass);
            near(packet.internal_energy_J, escaped_mass * e0, mass);
            near(packet.material_volume_m3, 2. * escaped_fraction * volume, volume);
            near(packet.momentum[0], -.5 * escaped_mass, mass);
            near(packet.momentum[1], .25 * escaped_mass, mass);
            near(packet.momentum[2], (-.75 + drift) * escaped_mass, mass);
            EXPECT_EQ(packet.drift_momentum[0], 0.);
            EXPECT_EQ(packet.drift_momentum[1], 0.);
            near(packet.drift_momentum[2], drift * escaped_mass, mass);
            EXPECT_EQ(packet.moments.moments.size(), expected_packet_moments.size());
            for (std::size_t q = 0; q < expected_packet_moments.size(); ++q)
                near(packet.moments.moments.at(q), expected_packet_moments[q], atoms.total_number());
        }

        for (std::size_t c = 0; c < advance.state.cells.size(); ++c)
        {
            const double z = live.mesh->cell_centroid(static_cast<LO>(c)).z;
            const double retained = z > target / 2. ? 2. * (1. - escaped_fraction) : 1.;
            const auto& cell = advance.state.cells[c];
            const double retained_mass = retained * mass;
            const double eos_volume = retained_mass * temperature / pressure;
            const double work = -pressure * (eos_volume - retained * volume);
            near(cell.number, retained * atoms.total_number(), atoms.total_number());
            near(cell.species_moles.at(0), retained_mass, mass);
            near(cell.internal_energy_J, retained_mass * e0 + work, mass);
            near(cell.advected_material_volume_m3, retained * volume, volume);
            near(cell.temperature_seed_K, temperature, t0);
            EXPECT_EQ(cell.carrier_pressure_pa, pressure);
            near(advance.mechanical_work_J.at(c), work, mass);
            const auto actual = expanded(advance.state, cell);
            const auto expected = pivot_moments(schema, retained);
            EXPECT_EQ(actual.size(), expected.size());
            for (std::size_t q = 0; q < expected.size(); ++q)
                near(actual.at(q), expected[q], atoms.total_number());
        }

        const auto report = report_eqmom_state(*live.mesh, advance.state);
        const double retained = 3. - 2. * escaped_fraction;
        near(report.mass_kg, retained * mass, mass);
        near(report.eos_volume_m3, retained * mass * temperature / pressure, volume);
        near(report.advected_material_volume_m3, retained * volume, volume);

        auto format = restart_binding(scheme, true, true);
        format.transport_identity = "supplied drift with absorbing cap zmax";
        const auto bytes = serialize_eqmom_restart(*live.mesh, advance.state, format, &motion);
        Fixture restored({0., 1., 2.}, false);
        EqmomPlanarMotion restored_motion(restored.mesh);
        const auto accepted_receiver = restored.state;
        const auto accepted_epoch = restored.mesh->geometry_epoch();
        EXPECT_ANY_THROW(restore_eqmom_restart(
            *restored.mesh, bytes, restored.state, restart_binding(scheme, true, true), &restored_motion));
        compare_state(restored.state, accepted_receiver);
        EXPECT_FALSE(restored_motion.has_active_trial());
        EXPECT_EQ(restored_motion.snapshot().surface_elevation(), 2.);
        EXPECT_EQ(restored.mesh->geometry_epoch(), accepted_epoch);
        restore_eqmom_restart(*restored.mesh, bytes, restored.state, format, &restored_motion);
        compare_state(advance.state, restored.state);
        live.flux(target, target, -.5 * drift);
        restored.flux(target, target, -.5 * drift);
        const auto a =
            advance_eqmom_planar_ale_with_escape(live.carrier, advance.state, motion, target, dt, "zmax", options);
        const auto b = advance_eqmom_planar_ale_with_escape(
            restored.carrier, restored.state, restored_motion, target, dt, "zmax", options);
        compare_state(a.advance.state, b.advance.state);
        compare_receipts(a.advance, b.advance);
        EXPECT_EQ(a.top_face_rows, b.top_face_rows);
    }
}

TEST(LowMachEqmomPlanarALEAndRestartTest, PlanarEscapeKeepsInwardAndIdleCapsClosed)
{
    for (const bool mixed : {false, true})
    {
        SCOPED_TRACE(mixed);
        constexpr double target = 2.25;
        for (const double drift : {-.5, 0.})
        {
            SCOPED_TRACE(drift);
            Fixture f({0., 1., 2.}, false, true);
            if (mixed)
                use_mixed_basis(f);
            check_ranks(*f.mesh, 2);
            set_top_donor(f, drift);
            EqmomPlanarMotion motion(f.mesh);
            f.flux(2., target, -.5 * drift);
            const EqmomSolverOptions options{.scheme = Scheme::TvdMc, .use_supplied_drift = true};
            const auto result =
                advance_eqmom_planar_ale_with_escape(f.carrier, f.state, motion, target, dt, "zmax", options);
            check_top_rows(f, result, target);
            const auto& advance = result.advance;
            EXPECT_EQ(advance.maximum_cfl, 0.);
            for (const auto& receipt : advance.owned_faces)
            {
                check_zero_packet(receipt.forward, *f.state.binding.schema);
                check_zero_packet(receipt.backward, *f.state.binding.schema);
            }
            auto expected = f.state;
            expected.step = 1;
            expected.time_s = dt;
            compare_state(advance.state, expected);
            for (const auto work : advance.mechanical_work_J)
                near(work, 0., Pivots{}.total_mass() * cv * t0);
        }
    }
}

TEST(LowMachEqmomPlanarALEAndRestartTest, PlanarEscapePreservesSweepAgainstOpposingCarrierAndDrift)
{
    constexpr double initial_surface = 2., target = 2.5, duration = 8.;
    constexpr double absolute = 0x1p1022, drift = -0x1p1023;
    constexpr double initial_fraction = (target - initial_surface) / 2.;
    constexpr double final_fraction = initial_fraction / (target / initial_surface);
    const double mass = Pivots{}.total_mass();
    for (const auto scheme : {Scheme::RealizableLinearSSPRK2, Scheme::TvdMc})
    {
        SCOPED_TRACE(static_cast<unsigned>(scheme));
        Fixture f({0., 1., 2.}, false);
        check_ranks(*f.mesh, 2);
        set_top_donor(f, drift);
        for (std::size_t c = 0; c < f.state.cells.size(); ++c)
            if (f.mesh->cell_centroid(static_cast<LO>(c)).z > 1.)
                f.state.cells[c].velocity.z = drift;
        for (const auto face : f.carrier.owned_face_ids())
        {
            const double axial_area = f.mesh->face_area_vector(face).z;
            const double rate = f.mesh->is_interior_face(face)           ? absolute
                                : is_upper_cap(f, face, initial_surface) ? (target - initial_surface) / duration
                                                                         : 0.;
            f.carrier.set_owned_value(face, rate * axial_area);
        }
        // The public planar adapter reads authoritative owned carrier values.
        EqmomPlanarMotion motion(f.mesh);
        const EqmomSolverOptions options{.scheme = scheme, .use_supplied_drift = true};
        const auto result =
            advance_eqmom_planar_ale_with_escape(f.carrier, f.state, motion, target, duration, "zmax", options);
        const auto& advance = result.advance;
        EXPECT_EQ(advance.euler_stages, 2u);
        EXPECT_EQ(advance.substep_durations_s, (std::vector<double>{duration}));
        EXPECT_EQ(advance.maximum_cfl, initial_fraction);
        // Interior carrier and drift cancel exactly. The surviving mesh sweep moves gas downward.
        // At stage two the MC retained bound pins the depleted donor to its center stock.
        const double trace = scheme == Scheme::TvdMc ? 1. - initial_fraction : 1.;
        const double transferred = .5 * (initial_fraction + final_fraction * trace) * mass;
        for (const auto face : f.carrier.owned_face_ids())
        {
            const auto& receipt = advance.owned_faces.at(f.carrier.owned_row(face));
            const bool interior = f.mesh->is_interior_face(face);
            const bool forward = f.mesh->face_area_vector(face).z < 0.;
            const auto& unused = forward ? receipt.backward : receipt.forward;
            const auto& moved = forward ? receipt.forward : receipt.backward;
            check_zero_packet(unused, *f.state.binding.schema);
            if (!interior)
            {
                check_zero_packet(moved, *f.state.binding.schema);
                continue;
            }
            near(moved.mass_kg, transferred, mass);
            // The two equal velocities sum outside binary64. Their mass-weighted momentum fits.
            const double momentum = std::scalbn(-transferred, 1024);
            const double drift_momentum = std::scalbn(-transferred, 1023);
            near(moved.momentum[2], momentum, momentum);
            near(moved.drift_momentum[2], drift_momentum, drift_momentum);
        }
    }
}

TEST(LowMachEqmomPlanarALEAndRestartTest, PlanarEscapeRejectsInvalidBoundaryFluxAndSharedDonorCfl)
{
    constexpr double target = 2.25, drift = .5;
    Fixture f({0., 1., 2.}, false);
    check_ranks(*f.mesh, 2);
    set_top_donor(f, drift);
    EqmomPlanarMotion motion(f.mesh);
    const auto epoch = f.mesh->geometry_epoch();
    // The top donor sends .5 through the cap and .25 to its lower neighbor.
    // Each rate alone fits the low CFL cap over dt. Their sum requires two substeps.
    f.flux(2., target, -.5);
    const auto accepted = f.state;
    EqmomSolverOptions options{
        .scheme = Scheme::TvdMc, .use_supplied_drift = true, .linear_cfl = .15, .max_substeps = 1};
    const auto expect_rejected = [&](std::string_view boundary)
    {
        EXPECT_ANY_THROW(
            (void) advance_eqmom_planar_ale_with_escape(f.carrier, f.state, motion, target, dt, boundary, options));
        EXPECT_FALSE(motion.has_active_trial());
        EXPECT_EQ(f.mesh->geometry_epoch(), epoch);
        EXPECT_EQ(motion.snapshot().surface_elevation(), 2.);
        for (std::size_t c = 0; c < f.mesh->num_owned_cells(); ++c)
            EXPECT_EQ(f.mesh->cell_volume(static_cast<LO>(c)), 1.);
        compare_state(f.state, accepted);
    };
    expect_rejected("zmax");
    options.linear_cfl = .25;
    expect_rejected("zmin");
    expect_rejected("xmin");
    expect_rejected("missing boundary");
    const auto& comm = *f.mesh->owned_cell_map()->getComm();
    if (comm.getSize() > 1)
        expect_rejected(comm.getRank() == 0 ? "zmax" : "zmin");

    for (const auto face : f.carrier.owned_face_ids())
        if (is_upper_cap(f, face, 2.))
            f.carrier.set_owned_value(face, (target - 2.) / dt + .125);
    f.carrier.sync_ghosts();
    expect_rejected("zmax");

    f.flux(2., target, -.5);
    for (const auto face : f.carrier.owned_face_ids())
        if (f.mesh->is_geometry_exterior_face(face) && f.mesh->face_centroid(face).z == 0.)
            f.carrier.set_owned_value(face, .125);
    f.carrier.sync_ghosts();
    expect_rejected("zmax");

    f.flux(2., target, -.5);
    const auto result = advance_eqmom_planar_ale_with_escape(f.carrier, f.state, motion, target, dt, "zmax", options);
    check_top_rows(f, result, target);
    EXPECT_EQ(result.advance.euler_stages, 2u);
    EXPECT_GT(result.advance.retained_limited_donors, 0u);
    near(result.advance.maximum_cfl, dt * .75, dt);
    Sum escape, interior;
    for (const auto face : f.carrier.owned_face_ids())
    {
        const auto& receipt = result.advance.owned_faces.at(f.carrier.owned_row(face));
        if (is_upper_cap(f, face, target))
            escape += receipt.forward.mass_kg;
        if (f.mesh->is_interior_face(face))
            interior += receipt.forward.mass_kg + receipt.backward.mass_kg;
    }
    const double escaped = reduce(*f.mesh, Teuchos::REDUCE_SUM, escape.value());
    const double mass = Pivots{}.total_mass();
    // At the second stage the top donor is the density minimum. The MC retained
    // bound pins its interior trace to the center too, so both receipts use one
    // stage-center stock and differ only by their swept volumes.
    constexpr double center_weight = .5 * dt * (1. + (1. - dt * .75) / (target / 2.));
    near(escaped, center_weight * .5 * mass, mass);
    near(reduce(*f.mesh, Teuchos::REDUCE_SUM, interior.value()), center_weight * .25 * mass, mass);
    const auto report = report_eqmom_state(*f.mesh, result.advance.state);
    near(report.mass_kg + escaped, 2. * mass, mass);
}

TEST(LowMachEqmomPlanarALEAndRestartTest, PlanarEscapeEnforcesTheEndpointStageCfl)
{
    constexpr double start = 2., target = 1.5, drift = .5;
    Fixture f({0., 1., 2.}, false);
    check_ranks(*f.mesh, 2);
    set_top_donor(f, drift);
    f.flux(start, target, -.5 * drift);
    EqmomPlanarMotion motion(f.mesh);
    EqmomSolverOptions options{
        .scheme = Scheme::TvdMc, .use_supplied_drift = true, .linear_cfl = .15, .max_substeps = 1};
    // At the first stage the outgoing cap uses .125 of the original cell volume.
    // The contracted end-stage cell would use 1/6 of its volume with the same substep.
    EXPECT_ANY_THROW(
        (void) advance_eqmom_planar_ale_with_escape(f.carrier, f.state, motion, target, dt, "zmax", options));
    EXPECT_FALSE(motion.has_active_trial());
    EXPECT_EQ(motion.snapshot().surface_elevation(), start);

    options.max_substeps = 2;
    const auto result = advance_eqmom_planar_ale_with_escape(f.carrier, f.state, motion, target, dt, "zmax", options);
    EXPECT_EQ(result.advance.euler_stages, 4u);
    EXPECT_EQ(result.advance.substep_durations_s, (std::vector<double>{dt / 2., dt / 2.}));
    near(result.advance.maximum_cfl, (dt / 2.) * drift / (target / start), dt);
}

TEST(LowMachEqmomPlanarALEAndRestartTest, MovingKineticRejectsIncompatibleCarrierWallFluxAndRollsBack)
{
    Fixture f({0., 1.}, false);
    check_ranks(*f.mesh, 1);
    EqmomPlanarMotion motion(f.mesh);
    const auto epoch = f.mesh->geometry_epoch();
    EqmomSolverOptions opts;
    opts.scheme = Scheme::KineticEuler;
    f.flux(1., .875);
    for (const auto face : f.carrier.owned_face_ids())
        if (is_upper_cap(f, face, 1.))
            f.carrier.set_owned_value(face, f.carrier.owned_value(face) + .03125);
    EXPECT_ANY_THROW((void) advance_eqmom_planar_ale(f.carrier, f.state, motion, .875, dt, opts));
    EXPECT_EQ(f.mesh->geometry_epoch(), epoch);
    EXPECT_FALSE(motion.has_active_trial());
    near(motion.snapshot().surface_elevation(), 1., 1.);
}

TEST(LowMachEqmomPlanarALEAndRestartTest, MovingKineticSuppliedDriftPreservesTheSweepOnAnOpposingInteriorFace)
{
    constexpr double start = 2., target = 2.5, duration = 8., absolute = 0x1p54;
    constexpr double fraction = (target - start) / 2.;
    Fixture f({0., 1., 2.}, false);
    check_ranks(*f.mesh, 2);
    for (auto& cell : f.state.cells)
        cell.drift_velocity = EqmomVector{0., 0., -absolute};
    for (const auto face : f.carrier.owned_face_ids())
    {
        const double axial_area = f.mesh->face_area_vector(face).z;
        const double rate = f.mesh->is_interior_face(face) ? absolute
                            : is_upper_cap(f, face, start) ? (target - start) / duration
                                                           : 0.;
        f.carrier.set_owned_value(face, rate * axial_area);
    }
    // Leave the input halo stale. The moving operator uses the original owned rate,
    // whose cancellation with slip leaves a downward quarter-cell mesh sweep.
    EqmomPlanarMotion motion(f.mesh);
    const EqmomSolverOptions options{.scheme = Scheme::KineticEuler, .use_supplied_drift = true};
    const auto result =
        advance_eqmom_planar_ale_with_escape(f.carrier, f.state, motion, target, duration, "zmax", options);
    EXPECT_EQ(result.advance.substep_durations_s, (std::vector<double>{duration}));
    near(result.advance.maximum_cfl, fraction, fraction);
    const double mass = Pivots{}.total_mass();
    for (const auto face : f.carrier.owned_face_ids())
    {
        const auto& packet = result.advance.owned_faces.at(f.carrier.owned_row(face));
        const bool forward = f.mesh->face_area_vector(face).z < 0.;
        const auto& unused = forward ? packet.backward : packet.forward;
        const auto& moved = forward ? packet.forward : packet.backward;
        check_zero_packet(unused, *f.state.binding.schema);
        if (f.mesh->is_interior_face(face))
            near(moved.mass_kg, fraction * mass, mass);
        else
            check_zero_packet(moved, *f.state.binding.schema);
    }
}

TEST(LowMachEqmomPlanarALEAndRestartTest, MovingKineticCapCanExhaustItsOnlyDonorExactly)
{
    Fixture f({0., 1.}, false);
    check_ranks(*f.mesh, 1);
    for (auto& cell : f.state.cells)
        cell.drift_velocity = EqmomVector{0., 0., 1. / dt};
    EqmomPlanarMotion motion(f.mesh);
    f.flux(1., 1.125);
    const EqmomSolverOptions options{
        .scheme = Scheme::KineticEuler, .use_supplied_drift = true, .kinetic_cfl = 1., .max_substeps = 1};
    const auto result = advance_eqmom_planar_ale_with_escape(f.carrier, f.state, motion, 1.125, dt, "zmax", options);
    EXPECT_EQ(result.advance.substep_durations_s, (std::vector<double>{dt}));
    EXPECT_DOUBLE_EQ(result.advance.maximum_cfl, 1.);
    const auto report = report_eqmom_state(*f.mesh, result.advance.state);
    EXPECT_EQ(report.number, 0.);
    EXPECT_EQ(report.mass_kg, 0.);
    EXPECT_EQ(report.internal_energy_J, 0.);
    EXPECT_EQ(report.advected_material_volume_m3, 0.);
    double escaped_mass = 0., escaped_volume = 0.;
    for (const auto row : result.top_face_rows)
    {
        const auto& packet = result.advance.owned_faces.at(row).forward;
        escaped_mass += packet.mass_kg;
        escaped_volume += packet.material_volume_m3;
    }
    const Pivots atoms;
    near(reduce(*f.mesh, Teuchos::REDUCE_SUM, escaped_mass), atoms.total_mass(), atoms.total_mass());
    const double volume = atoms.volume(t0, p0, false);
    near(reduce(*f.mesh, Teuchos::REDUCE_SUM, escaped_volume), volume, volume);
    for (const double work : result.advance.mechanical_work_J)
        EXPECT_EQ(work, 0.);
}

TEST(LowMachEqmomPlanarALEAndRestartTest, MixedKineticCapAndInteriorShareOneNearCflDonor)
{
    Fixture f({0., 1., 2.}, false);
    use_mixed_basis(f);
    check_ranks(*f.mesh, 2);
    const auto& schema = *f.state.binding.schema;
    const Pivots atoms;
    constexpr double target = 2.125, retained = 1. / 32, fraction = (1 - retained) / 2;
    const double initial_kg = atoms.total_mass(), initial_volume = atoms.volume(t0, p0, false);
    EqmomPlanarMotion motion(f.mesh);
    // Positive drift exits the cap. The downward relative carrier at the
    // interior face wins over the same upward drift and spends the top stock.
    const double speed = fraction / dt;
    f.flux(2., target, -2 * speed);
    EqmomSolverOptions options{.scheme = Scheme::KineticEuler, .kinetic_cfl = 1., .max_substeps = 1};
    options.slip = [speed](const EqmomSlipSample&, const EqmomSolverCell&) { return EqmomVector{0., 0., speed}; };
    const auto result = advance_eqmom_planar_ale_with_escape(f.carrier, f.state, motion, target, dt, "zmax", options);
    check_top_rows(f, result, target);
    ASSERT_EQ(result.advance.substep_durations_s.size(), 1u);
    near(result.advance.maximum_cfl, 1 - retained, 1 - retained);
    const auto outgoing = pivot_moments(schema, fraction);
    double maximum_error = 0;
    const auto check = [&](double actual, double expected)
    {
        near(actual, expected, expected);
        if (expected > 0)
            maximum_error = std::max(maximum_error, std::abs(actual - expected) / expected);
    };
    for (const auto face : f.carrier.owned_face_ids())
    {
        const auto& receipt = result.advance.owned_faces.at(f.carrier.owned_row(face));
        const auto cap =
            std::ranges::find(result.top_face_rows, f.carrier.owned_row(face)) != result.top_face_rows.end();
        const bool interior = f.mesh->is_interior_face(face);
        if (!cap && !interior)
        {
            check_zero_packet(receipt.forward, schema);
            check_zero_packet(receipt.backward, schema);
            continue;
        }
        const bool forward = cap || f.mesh->face_area_vector(face).z < 0.;
        const auto& packet = forward ? receipt.forward : receipt.backward;
        check_zero_packet(forward ? receipt.backward : receipt.forward, schema);
        ASSERT_EQ(packet.moments.moments.size(), outgoing.size());
        for (std::size_t k = 0; k < outgoing.size(); ++k)
            check(packet.moments.moments[k], outgoing[k]);
        check(packet.mass_kg, fraction * initial_kg);
        check(packet.species_moles.front(), fraction * initial_kg);
        check(packet.material_volume_m3, fraction * initial_volume);
    }
    for (std::size_t c = 0; c < result.advance.state.cells.size(); ++c)
    {
        const auto cell = static_cast<LO>(c);
        const double scale = f.mesh->cell_centroid(cell).z > target / 2 ? retained : 1 + fraction;
        const auto expected = pivot_moments(schema, scale);
        const auto& stock = result.advance.state.cells[c];
        const auto moments = expanded(result.advance.state, stock);
        for (std::size_t k = 0; k < expected.size(); ++k)
            check(moments[k], expected[k]);
        check(stock.species_moles.front(), scale * initial_kg);
        check(stock.advected_material_volume_m3, scale * initial_volume);
        // The ideal EOS at the prescribed original pressure recovers the
        // carried volume, hence no compression work in this transport case.
        near(result.advance.mechanical_work_J[c], 0., p0 * scale * initial_volume);
        Sum sweep;
        for (const auto face : f.mesh->faces(cell))
            sweep += (f.mesh->owner_cell(face) == cell ? 1. : -1.) * motion.face_mesh_fluxes()[face];
        near(dt * sweep.value(), target / 2 - 1., target / 2 - 1.);
    }
    std::ostringstream metric;
    metric << std::scientific << reduce(*f.mesh, Teuchos::REDUCE_MAX, maximum_error);
    testing::Test::RecordProperty("max_mixed_near_cfl_relative_error", metric.str());
}

std::uint64_t word_at(std::span<const std::byte> bytes, std::size_t offset)
{
    std::uint64_t word = 0;
    for (std::size_t k = 0; k < 8; ++k)
        word |= std::to_integer<std::uint64_t>(bytes[offset + k]) << (8 * k);
    return word;
}

TEST(LowMachEqmomPlanarALEAndRestartTest, FixedV13RestartsAllTransportSchemesAndContinues)
{
    // Fixed v13 wire tags include capillarity for every case and supplied drift for implicit transport.
    constexpr std::array cases{std::pair{Scheme::NativeImplicit, 0x18u}, std::pair{Scheme::KineticEuler, 0x09u},
        std::pair{Scheme::RealizableLinearSSPRK2, 0x0au}, std::pair{Scheme::TvdMc, 0x0bu}};
    for (const auto& [scheme, expected_tag] : cases)
    {
        SCOPED_TRACE(static_cast<unsigned>(scheme));
        Fixture live({0., 1., 2.}, true, true);
        check_ranks(*live.mesh, 2);
        EqmomSolverOptions opts;
        opts.scheme = scheme;
        opts.use_supplied_drift = scheme == Scheme::NativeImplicit;
        if (scheme == Scheme::KineticEuler)
            opts.slip = [](const EqmomSlipSample& sample, const EqmomSolverCell&)
            { return EqmomVector{0., 0., .015625 * (sample.point.physical_mass_kg - 1.)}; };
        const auto format = restart_binding(scheme, false, opts.use_supplied_drift);
        live.flux(2., 2., .125);
        live.state = advance_eqmom_fixed(live.carrier, live.state, dt, opts).state;
        const auto bytes = serialize_eqmom_restart(*live.mesh, live.state, format);
        ASSERT_GE(bytes.size(), 24u);
        EXPECT_EQ(word_at(bytes, 16), expected_tag);
        Fixture restored({0., 1., 2.}, true);
        restored.state.step = 47;
        restored.flux(2., 2., .125);
        restore_eqmom_restart(*restored.mesh, bytes, restored.state, format);
        EXPECT_TRUE(serialize_eqmom_restart(*restored.mesh, restored.state, format) == bytes);
        compare_state(live.state, restored.state);
        const auto a = advance_eqmom_fixed(live.carrier, live.state, dt, opts);
        const auto b = advance_eqmom_fixed(restored.carrier, restored.state, dt, opts);
        compare_state(a.state, b.state);
        compare_receipts(a, b);
        const auto stats = report_eqmom_state(*live.mesh, a.state);
        const Pivots atoms;
        near(stats.number, 3. * atoms.total_number(), atoms.total_number());
        near(stats.mass_kg, 3. * atoms.total_mass(), atoms.total_mass());
        near(stats.internal_energy_J, 3. * atoms.total_mass() * e0, atoms.total_mass() * cv * t0);
    }
}

TEST(LowMachEqmomPlanarALEAndRestartTest, MixedV13PlanarRestartContinuesAndReportsContractedKg)
{
    for (const auto scheme : planar_schemes)
    {
        SCOPED_TRACE(static_cast<int>(scheme));
        Fixture live({0., 1., 2.}, false);
        Fixture readback({0., 1., 2.}, false);
        check_ranks(*live.mesh, 2);
        use_mixed_basis(live);
        use_mixed_basis(readback);
        constexpr double first = 1.875, second = 2.125, relative = .0625;
        EqmomPlanarMotion live_motion(live.mesh), read_motion(readback.mesh);
        EqmomSolverOptions options;
        options.scheme = scheme;
        const auto format = restart_binding(options.scheme, true);
        live.flux(2., first, relative);
        live.state = advance_eqmom_planar_ale(live.carrier, live.state, live_motion, first, dt, options).state;
        const auto bytes = serialize_eqmom_restart(*live.mesh, live.state, format, &live_motion);
        restore_eqmom_restart(*readback.mesh, bytes, readback.state, format, &read_motion);
        compare_state(live.state, readback.state);
        live.flux(first, second, relative);
        readback.flux(first, second, relative);
        const auto a = advance_eqmom_planar_ale(live.carrier, live.state, live_motion, second, dt, options);
        const auto b = advance_eqmom_planar_ale(readback.carrier, readback.state, read_motion, second, dt, options);
        compare_state(a.state, b.state);
        compare_receipts(a, b);
        const auto report = report_eqmom_state(*live.mesh, a.state);
        const Pivots atoms;
        near(report.mass_kg, 2 * atoms.total_mass(), atoms.total_mass());
        near(report.moment_mass_kg, 2 * atoms.total_mass(), atoms.total_mass());
        ASSERT_EQ(report.segments.size(), 3u);
        EXPECT_EQ(report.segments[0].moments.size(), 5u);
        near(report.segments[0].mass_kg, 2 * atoms.number[0] * atoms.mass[0], atoms.total_mass());
    }
}

TEST(LowMachEqmomPlanarALEAndRestartTest, PlanarV13RestoresFreshMotionAndContinues)
{
    Pivots atoms;
    atoms.mass[0] = 1.;
    for (const auto scheme : planar_schemes)
    {
        SCOPED_TRACE(static_cast<unsigned>(scheme));
        constexpr double first = 1.875, second = 2.125, relative = .0625;
        Fixture live({0., 1., 2.}, true);
        check_ranks(*live.mesh, 2);
        for (auto& cell : live.state.cells)
            cell = initial_cell(live.state.binding, 1., atoms);
        EqmomPlanarMotion live_motion(live.mesh);
        EqmomSolverOptions opts;
        opts.scheme = scheme;
        const auto format = restart_binding(scheme, true);
        live.flux(2., first, relative);
        live.state = advance_eqmom_planar_ale(live.carrier, live.state, live_motion, first, dt, opts).state;
        const auto bytes = serialize_eqmom_restart(*live.mesh, live.state, format, &live_motion);
        Fixture restored({0., 1., 2.}, true);
        EqmomPlanarMotion restored_motion(restored.mesh);
        restore_eqmom_restart(*restored.mesh, bytes, restored.state, format, &restored_motion);
        compare_state(live.state, restored.state);
        for (const auto& cell : restored.state.cells)
        {
            const auto& schema = *restored.state.binding.schema;
            const auto moments = eqmom_unpack_moments(schema, cell.number, cell.species_moles, cell.shape);
            const auto inverted = invert_eqmom_moments(schema, moments);
            EXPECT_EQ(inverted.segments.at(0).status, EqmomInversionStatus::EndpointDirac);
            EXPECT_EQ(inverted.segments.at(0).components.front().physical_mean_kg, atoms.mass[0]);
        }
        near(restored_motion.snapshot().surface_elevation(), first, first);
        live.flux(first, second, relative);
        restored.flux(first, second, relative);
        const auto a = advance_eqmom_planar_ale(live.carrier, live.state, live_motion, second, dt, opts);
        const auto b = advance_eqmom_planar_ale(restored.carrier, restored.state, restored_motion, second, dt, opts);
        compare_state(a.state, b.state);
        compare_receipts(a, b);
        for (std::size_t i = 0; i < a.mechanical_work_J.size(); ++i)
            near(a.mechanical_work_J[i], b.mechanical_work_J[i], p0 * atoms.volume(t0, p0, true));
        near(restored_motion.snapshot().surface_elevation(), second, second);
    }
}

void set_word(std::vector<std::byte>& bytes, std::size_t offset, std::uint64_t word)
{
    for (std::size_t k = 0; k < 8; ++k)
        bytes.at(offset + k) = static_cast<std::byte>((word >> (8 * k)) & 255);
}

void refresh_checksum(std::vector<std::byte>& bytes)
{
    std::uint64_t hash = 14695981039346656037ull;
    for (const auto byte : std::span<const std::byte>{bytes}.first(bytes.size() - 8))
    {
        hash ^= std::to_integer<std::uint64_t>(byte);
        hash *= 1099511628211ull;
    }
    set_word(bytes, bytes.size() - 8, hash);
}

std::vector<std::uint64_t> geometry_stamp(const EqmomMesh& mesh, const EqmomPlanarMotion& motion)
{
    std::vector<std::uint64_t> result{mesh.geometry_epoch(), motion.diagnostics().old_geometry_epoch,
        motion.diagnostics().new_geometry_epoch, static_cast<std::uint64_t>(motion.has_active_trial())};
    const auto store = [&](double d) { result.push_back(std::bit_cast<std::uint64_t>(d)); };
    const auto vector = [&](const EqmomVector& x)
    {
        store(x.x);
        store(x.y);
        store(x.z);
    };
    const auto& diagnostics = motion.diagnostics();
    for (const double x : {diagnostics.old_surface_elevation, diagnostics.new_surface_elevation, diagnostics.time_step,
             diagnostics.maximum_absolute_gcl_residual, diagnostics.maximum_normalized_gcl_residual})
        store(x);
    for (std::size_t i = 0; i < mesh.num_local_cells(); ++i)
    {
        const auto cell = static_cast<LO>(i);
        store(mesh.cell_volume(cell));
        vector(mesh.cell_centroid(cell));
    }
    for (std::size_t i = 0; i < mesh.num_faces(); ++i)
    {
        const auto face = static_cast<LO>(i);
        vector(mesh.face_centroid(face));
        vector(mesh.face_area_vector(face));
    }
    for (const auto span : {motion.old_cell_volumes(), motion.new_cell_volumes(), motion.face_mesh_fluxes()})
        for (double d : span)
            store(d);
    return result;
}

std::vector<std::byte> step_receipt_bytes(const EqmomAdvancementResult& result)
{
    namespace IO = Testing::QbmmRestart;
    std::vector<std::byte> bytes;
    const auto word = [&](std::uint64_t v) { IO::append_restart_word(bytes, v); };
    const auto real = [&](double v) { word(std::bit_cast<std::uint64_t>(v)); };
    const auto block = [&](std::span<const double> values)
    {
        word(values.size());
        for (const auto value : values)
            real(value);
    };
    word(result.owned_faces.size());
    for (const auto& face : result.owned_faces)
        for (const auto* packet : {&face.forward, &face.backward})
        {
            block(packet->species_moles);
            block(packet->moments.moments);
            block(packet->momentum);
            block(packet->drift_momentum);
            real(packet->internal_energy_J);
            real(packet->material_volume_m3);
            real(packet->mass_kg);
        }
    block(result.mechanical_work_J);
    block(result.substep_durations_s);
    for (const double number :
        {result.maximum_cfl, result.maximum_balance_residual, result.maximum_stored_matrix_residual})
        real(number);
    for (const auto count : {result.euler_stages, result.sweeps, result.limited_donors, result.retained_limited_donors,
             result.returned_packets})
        word(count);
    return bytes;
}

constexpr double birth_kg = .400390625; // Integral on [0,1] of (1/8 + x)^3.
constexpr double birth_count = .5;

EqmomPopulationEndpoint prepare_planar_birth(
    Fixture& fixture, EqmomClosureVersions versions = eqmom_test::centered_versions)
{
    auto cubic = beta(.001953125, 1.423828125, 2, 4); // exact root origin 1/8, root width 1
    cubic.coordinate = EqmomCoordinateKind::CubeRootPhysicalMass;
    const bool capillary = static_cast<bool>(fixture.state.binding.surface_tension);
    fixture.state.binding = binding(fixture.species_catalog, capillary, {cubic}, 1., versions);
    const auto& schema = *fixture.state.binding.schema;
    auto source = eqmom_test::targeted_birth_endpoint(
        schema, birth_count, birth_kg, {EqmomBetaBirthWidthBasis::AbsoluteLocal, .5});
    const auto& native = source.species.dispersedPopulations.front().amounts;
    Sum volume;
    for (const auto& sample : source.quadrature.points)
        volume += sample.weight * sphere_volume(sample.physical_mass_kg, t0, p0, capillary ? sigma0 : 0.);
    for (auto& cell : fixture.state.cells)
        cell = {native, source.population.number, native[0] * e0, source.population.shape, volume.value(), {},
            EqmomVector{0., 0., .5}, t0, p0};
    return source;
}

TEST(LowMachEqmomPlanarALEAndRestartTest, V3BroadenedBirthClosedPistonWorkAndLateRollback)
{
    constexpr double target = .875;
    constexpr double gas_mass = birth_count * birth_kg;
    for (const bool capillary : {false, true})
        for (const auto scheme : planar_schemes)
        {
            SCOPED_TRACE(::testing::Message() << capillary << ' ' << static_cast<int>(scheme));
            Fixture live({0., 1.}, capillary);
            check_ranks(*live.mesh, 1);
            const auto source = prepare_planar_birth(live);
            const auto physical_volume = [&](double t, double p)
            {
                Sum total;
                for (const auto& sample : source.quadrature.points)
                    total += sample.weight * sphere_volume(sample.physical_mass_kg, t, p, capillary ? sigma0 : 0.);
                return total.value();
            };
            const double work_volume = physical_volume(t0, p0), change = (target - 1.) * work_volume;
            const auto temperature = [&](double p) { return t0 - p * change / (cv * gas_mass); };
            double lo = 4., hi = 16.;
            for (int i = 0; i < 64; ++i)
            {
                const double p = std::midpoint(lo, hi);
                if (physical_volume(temperature(p), p) > target * work_volume)
                    lo = p;
                else
                    hi = p;
            }
            const double p = std::midpoint(lo, hi);
            const std::vector<double> pressures(live.state.cells.size(), p);
            EqmomSolverOptions options{.scheme = scheme, .planar_carrier_pressures_pa = pressures};
            EqmomPlanarMotion motion(live.mesh);
            const auto old_epoch = live.mesh->geometry_epoch();
            live.flux(1., target);
            auto advanced = advance_eqmom_planar_ale(live.carrier, live.state, motion, target, dt, options);
            const auto report = report_eqmom_state(*live.mesh, advanced.state);
            EXPECT_EQ(live.mesh->geometry_epoch(), old_epoch + 1);
            EXPECT_EQ(motion.diagnostics().new_geometry_epoch, live.mesh->geometry_epoch());
            EXPECT_EQ(motion.snapshot().surface_elevation(), target);
            EXPECT_EQ(report.segments[0].status_counts[4], 1u);
            near(report.mass_kg, gas_mass, gas_mass);
            near(report.moment_mass_kg, gas_mass, gas_mass);
            near(report.eos_volume_m3, target * work_volume, work_volume);
            near(report.advected_material_volume_m3, work_volume, work_volume);
            for (std::size_t c = 0; c < advanced.state.cells.size(); ++c)
            {
                const auto& cell = advanced.state.cells[c];
                near(cell.temperature_seed_K, temperature(p), t0);
                near(advanced.mechanical_work_J[c], -p * change, p0 * work_volume);
                near(cell.internal_energy_J - gas_mass * e0, -p * change, p0 * work_volume);
            }

            // Throw from a local kinetic callback after entering the trial
            // geometry. Empty owners must reach the same collective rollback.
            const auto format = restart_binding(scheme, true);
            const auto accepted = serialize_eqmom_restart(*live.mesh, advanced.state, format, &motion);
            const auto stamp = geometry_stamp(*live.mesh, motion);
            const auto receipt = step_receipt_bytes(advanced);
            bool injected = false;
            EqmomSolverOptions reject{.scheme = Scheme::KineticEuler};
            reject.slip = [&](const EqmomSlipSample&, const EqmomSolverCell&) -> EqmomVector
            {
                if (live.mesh->owned_cell_map()->getComm()->getRank() == 0)
                {
                    injected = true;
                    EXPECT_TRUE(motion.has_active_trial());
                    throw std::runtime_error("one-rank kinetic rejection");
                }
                return {};
            };
            live.flux(target, 1.);
            EXPECT_ANY_THROW((void) advance_eqmom_planar_ale(live.carrier, advanced.state, motion, 1., dt, reject));
            EXPECT_EQ(reduce(*live.mesh, Teuchos::REDUCE_SUM, static_cast<int>(injected)), 1);
            EXPECT_EQ(geometry_stamp(*live.mesh, motion), stamp);
            EXPECT_EQ(serialize_eqmom_restart(*live.mesh, advanced.state, format, &motion), accepted);
            EXPECT_EQ(step_receipt_bytes(advanced), receipt);
        }
}

TEST(LowMachEqmomPlanarALEAndRestartTest, V3BroadenedBirthEscapesThroughTheAdmittedCap)
{
    constexpr double ratio = 1.125, rate = .5, pressure = 6.;
    constexpr double first = rate * dt;
    constexpr double gas_mass = birth_count * birth_kg, gas_volume = gas_mass * t0 / p0;
    constexpr double temperature = (cv * t0 + pressure * t0 / p0) / (cv + 1.);
    for (const auto scheme : {Scheme::KineticEuler, Scheme::RealizableLinearSSPRK2, Scheme::TvdMc})
    {
        SCOPED_TRACE(static_cast<int>(scheme));
        const bool kinetic = scheme == Scheme::KineticEuler;
        const int cells = kinetic ? 1 : 2;
        const double target = ratio * cells;
        Fixture f(kinetic ? ArrReal{0., 1.} : ArrReal{0., 1., 2.}, false);
        check_ranks(*f.mesh, cells);
        const auto birth = prepare_planar_birth(f);
        const double lost = kinetic ? first : .5 * (first + (1 - first) * first / ratio);
        for (std::size_t c = 0; c < f.state.cells.size(); ++c)
            if (!kinetic && f.mesh->cell_centroid(static_cast<LO>(c)).z < 1.)
                f.state.cells[c].drift_velocity = EqmomVector{};
        const std::vector<double> pressures(f.state.cells.size(), pressure);
        const EqmomSolverOptions options{
            .scheme = scheme, .use_supplied_drift = true, .planar_carrier_pressures_pa = pressures};
        EqmomPlanarMotion motion(f.mesh);
        const auto epoch = f.mesh->geometry_epoch();
        f.flux(cells, target, kinetic ? 0. : -rate / 2.);
        const auto result =
            advance_eqmom_planar_ale_with_escape(f.carrier, f.state, motion, target, dt, "zmax", options);
        check_top_rows(f, result, target);
        EXPECT_EQ(f.mesh->geometry_epoch(), epoch + 1);
        const auto& schema = *f.state.binding.schema;
        for (const auto face : f.carrier.owned_face_ids())
        {
            const auto& receipt = result.advance.owned_faces[f.carrier.owned_row(face)];
            check_zero_packet(receipt.backward, schema);
            if (is_upper_cap(f, face, target))
            {
                const auto& packet = receipt.forward;
                near(packet.mass_kg, lost * gas_mass, gas_mass);
                near(packet.species_moles[0], lost * gas_mass, gas_mass);
                near(packet.material_volume_m3, lost * gas_volume, gas_volume);
                for (std::size_t k = 0; k < birth.moments.moments.size(); ++k)
                    near(packet.moments.moments[k], lost * birth.moments.moments[k], birth_count);
            }
            else
                check_zero_packet(receipt.forward, schema);
        }
        const auto report = report_eqmom_state(*f.mesh, result.advance.state);
        EXPECT_EQ(report.segments[0].status_counts[4], static_cast<unsigned long long>(cells));
        near(report.mass_kg, (cells - lost) * gas_mass, gas_mass);
        near(report.advected_material_volume_m3, (cells - lost) * gas_volume, gas_volume);
        const double eos_volume = (cells - lost) * gas_mass * temperature / pressure;
        near(report.eos_volume_m3, eos_volume, gas_volume);
        for (std::size_t c = 0; c < result.advance.state.cells.size(); ++c)
        {
            const auto& retained = result.advance.state.cells[c];
            const bool cap_donor = kinetic || f.mesh->cell_centroid(static_cast<LO>(c)).z > target / 2.;
            const double remaining = cap_donor ? 1 - lost : 1.;
            const auto actual = expanded(result.advance.state, retained);
            for (std::size_t k = 0; k < actual.size(); ++k)
                near(actual[k], remaining * birth.moments.moments[k], birth_count);
            const double local_eos = remaining * gas_mass * temperature / pressure;
            near(
                result.advance.mechanical_work_J[c], -pressure * (local_eos - remaining * gas_volume), p0 * gas_volume);
        }
    }
}

TEST(LowMachEqmomPlanarALEAndRestartTest, V13RejectsBothInversionPolicyMismatchesBeforeMutation)
{
    for (const bool receiver_v3 : {false, true})
    {
        SCOPED_TRACE(receiver_v3);
        Fixture writer({0., 1.}, true), receiver({0., 1.}, true);
        check_ranks(*writer.mesh, 1);
        const auto legacy = EqmomClosureVersions{};
        (void) prepare_planar_birth(writer, receiver_v3 ? legacy : eqmom_test::centered_versions);
        (void) prepare_planar_birth(receiver, receiver_v3 ? eqmom_test::centered_versions : legacy);
        ASSERT_NE(writer.state.binding.schema->fingerprint(), receiver.state.binding.schema->fingerprint());
        EqmomPlanarMotion producer(writer.mesh), destination(receiver.mesh);
        const auto format = restart_binding(Scheme::NativeImplicit, true);
        writer.flux(1., .875);
        writer.state = advance_eqmom_planar_ale(writer.carrier, writer.state, producer, .875, dt).state;
        const auto incompatible = serialize_eqmom_restart(*writer.mesh, writer.state, format, &producer);
        receiver.flux(1., .9375);
        const auto prior = advance_eqmom_planar_ale(receiver.carrier, receiver.state, destination, .9375, dt);
        receiver.state = prior.state;
        const auto accepted = serialize_eqmom_restart(*receiver.mesh, receiver.state, format, &destination);
        const auto stamp = geometry_stamp(*receiver.mesh, destination);
        const auto receipts = step_receipt_bytes(prior);
        const auto& comm = *receiver.mesh->owned_cell_map()->getComm();
        for (const bool only_last_rank : {false, true})
        {
            const bool send_mismatch = !only_last_rank || comm.getRank() == comm.getSize() - 1;
            if (only_last_rank && send_mismatch && comm.getSize() > 1)
                EXPECT_EQ(receiver.mesh->num_owned_cells(), 0u);
            try
            {
                restore_eqmom_restart(
                    *receiver.mesh, send_mismatch ? incompatible : accepted, receiver.state, format, &destination);
                ADD_FAILURE() << "Accepted a different v13 inversion policy.";
            }
            catch (const std::exception& error)
            {
                if (send_mismatch)
                    EXPECT_NE(std::string_view{error.what()}.find("canonical population schema differs"),
                        std::string_view::npos);
            }
            EXPECT_EQ(geometry_stamp(*receiver.mesh, destination), stamp);
            EXPECT_EQ(serialize_eqmom_restart(*receiver.mesh, receiver.state, format, &destination), accepted);
            EXPECT_EQ(step_receipt_bytes(prior), receipts);
        }
    }
}

std::vector<std::byte> archive_without_local_epoch(std::vector<std::byte> bytes);

TEST(LowMachEqmomPlanarALEAndRestartTest, IntactEscapeUsesStageLaplaceVolumesAndRestartsWithCarrierWork)
{
    constexpr double target = 2.25, pressure = 6., drift = .5;
    const Pivots atoms;
    const double mass = atoms.total_mass(), v7 = atoms.volume(t0, 7., true), v8 = atoms.volume(t0, p0, true);
    for (const auto scheme : {Scheme::KineticEuler, Scheme::RealizableLinearSSPRK2, Scheme::TvdMc})
    {
        SCOPED_TRACE(static_cast<int>(scheme));
        const bool kinetic = scheme == Scheme::KineticEuler;
        Fixture f({0., 1., 2.}, true);
        check_ranks(*f.mesh, 2);
        set_top_donor(f, drift);
        for (std::size_t c = 0; c < f.state.cells.size(); ++c)
            if (f.mesh->cell_centroid(static_cast<LO>(c)).z < 1.)
            {
                f.state.cells[c].carrier_pressure_pa = 7.;
                f.state.cells[c].advected_material_volume_m3 = v7;
            }
        // Match the interior rate to the cap. Kinetic uses the upwind sample velocity.
        // SSPRK2 interpolates half the top drift onto this equal-width interior face.
        f.flux(2., target, kinetic ? drift : drift / 2.);
        EqmomPlanarMotion motion(f.mesh);
        const auto original = f.state;
        const std::vector<double> pressures(f.state.cells.size(), pressure);
        EqmomSolverOptions options{.scheme = scheme,
            .use_supplied_drift = !kinetic,
            .kinetic_cfl = 1. / 16.,
            .max_substeps = 2,
            .planar_carrier_pressures_pa = pressures,
            .escape_policy = EqmomEscapePolicy::IntactBubbles};
        if (kinetic)
            options.slip = [](const EqmomSlipSample& sample, const EqmomSolverCell& cell)
            {
                const double m = sample.point.physical_mass_kg;
                const double v = sphere_volume(m, sample.temperature_K, cell.carrier_pressure_pa, sigma0);
                const double radius = std::cbrt(3. * v / (4. * std::numbers::pi));
                near(sample.volume_m3, v, v);
                near(sample.radius_m, radius, radius);
                near(sample.absolute_pressure_pa, cell.carrier_pressure_pa + 2. * sigma0 / radius, p0);
                near(sample.internal_energy_J, m * (e0 + cv * (sample.temperature_K - t0)), m * cv * t0);
                return cell.drift_velocity.value();
            };
        const auto result =
            advance_eqmom_planar_ale_with_escape(f.carrier, f.state, motion, target, dt, "zmax", options);
        check_top_rows(f, result, target);
        compare_state(f.state, original);
        const auto& step = result.advance;
        EXPECT_EQ(step.euler_stages, 2u);
        EXPECT_EQ(step.substep_durations_s, kinetic ? std::vector<double>(2, dt / 2.) : std::vector<double>{dt});
        // Stage one replaces exactly the material leaving the top cell at T0. Incoming W
        // originates at 7 Pa, so the next outlet must use the recovered 8 Pa EOS volume.
        // Kinetic takes two half steps at bulk volumes 1 and 17/16. SSPRK2 averages
        // two full Euler packet sets at volumes 1 and 9/8.
        const double fraction = kinetic ? 1. / 16. + 1. / 17. : .5 * (1. / 8. + 1. / 9.);
        const double lost = fraction * mass;
        const auto& schema = *f.state.binding.schema;
        const auto expected = pivot_moments(schema, fraction);
        for (const auto row : result.top_face_rows)
        {
            const auto& face = step.owned_faces.at(row);
            check_zero_packet(face.backward, schema);
            const auto& packet = face.forward;
            near(packet.mass_kg, lost, mass);
            near(packet.species_moles.at(0), lost, mass);
            near(packet.internal_energy_J, lost * e0, mass * e0);
            near(packet.material_volume_m3, fraction * v8, v8);
            near(packet.momentum[0], -.5 * lost, mass);
            near(packet.momentum[1], .25 * lost, mass);
            near(packet.momentum[2], (-.75 + drift) * lost, mass);
            near(packet.drift_momentum[2], drift * lost, mass);
            EXPECT_EQ(packet.drift_momentum[0], 0.);
            EXPECT_EQ(packet.drift_momentum[1], 0.);
            EXPECT_EQ(packet.moments.moments.size(), expected.size());
            for (std::size_t q = 0; q < expected.size(); ++q)
                near(packet.moments.moments.at(q), expected[q], atoms.total_number());
        }
        const auto report = report_eqmom_state(*f.mesh, step.state);
        near(report.number, (2. - fraction) * atoms.total_number(), atoms.total_number());
        near(report.mass_kg, 2. * mass - lost, mass);
        near(report.advected_material_volume_m3, v7 + v8 - fraction * v8, v7 + v8);
        const double global_work = reduce(*f.mesh, Teuchos::REDUCE_SUM,
            std::accumulate(step.mechanical_work_J.begin(), step.mechanical_work_J.end(), 0.));
        near(report.internal_energy_J + lost * e0, 2. * mass * e0 + global_work, mass * cv * t0);
        for (std::size_t c = 0; c < step.state.cells.size(); ++c)
        {
            const auto& cell = step.state.cells[c];
            const double scale = cell.species_moles.front() / mass;
            const double volume = scale * atoms.volume(cell.temperature_seed_K, pressure, true);
            const double work = -pressure * (volume - cell.advected_material_volume_m3);
            EXPECT_EQ(cell.carrier_pressure_pa, pressure);
            near(step.mechanical_work_J.at(c), work, pressure * v8);
            near(cell.internal_energy_J, scale * mass * e0 + work, mass * cv * t0);
            near(cell.internal_energy_J, scale * mass * (e0 + cv * (cell.temperature_seed_K - t0)), mass * cv * t0);
        }

        auto format = restart_binding(scheme, true, options.use_supplied_drift);
        format.transport_identity = "intact escape at zmax";
        format.escape_policy = options.escape_policy;
        const auto bytes = serialize_eqmom_restart(*f.mesh, step.state, format, &motion);
        Fixture restored({0., 1., 2.}, true);
        EqmomPlanarMotion restored_motion(restored.mesh);
        const auto stamp = geometry_stamp(*restored.mesh, restored_motion);
        const auto before = serialize_eqmom_restart(*restored.mesh, restored.state, format, &restored_motion);
        auto incompatible = format;
        incompatible.escape_policy = EqmomEscapePolicy::CapillaryFree;
        EXPECT_ANY_THROW(restore_eqmom_restart(*restored.mesh, bytes, restored.state, incompatible, &restored_motion));
        EXPECT_EQ(geometry_stamp(*restored.mesh, restored_motion), stamp);
        EXPECT_EQ(serialize_eqmom_restart(*restored.mesh, restored.state, format, &restored_motion), before);
        restore_eqmom_restart(*restored.mesh, bytes, restored.state, format, &restored_motion);
        compare_state(step.state, restored.state);
        f.flux(target, target, kinetic ? 0. : -drift / 2.);
        restored.flux(target, target, kinetic ? 0. : -drift / 2.);
        const auto a = advance_eqmom_planar_ale_with_escape(f.carrier, step.state, motion, target, dt, "zmax", options);
        const auto b = advance_eqmom_planar_ale_with_escape(
            restored.carrier, restored.state, restored_motion, target, dt, "zmax", options);
        EXPECT_EQ(a.top_face_rows, b.top_face_rows);
        EXPECT_EQ(step_receipt_bytes(a.advance), step_receipt_bytes(b.advance));
        const auto uninterrupted = serialize_eqmom_restart(*f.mesh, a.advance.state, format, &motion);
        const auto resumed = serialize_eqmom_restart(*restored.mesh, b.advance.state, format, &restored_motion);
        EXPECT_EQ(archive_without_local_epoch(uninterrupted), archive_without_local_epoch(resumed));
    }
}

TEST(LowMachEqmomPlanarALEAndRestartTest, IntactEscapeRejectsUnsupportedPoliciesBeforeMutation)
{
    Fixture f({0., 1., 2.}, true);
    check_ranks(*f.mesh, 2);
    set_top_donor(f, .5);
    EqmomPlanarMotion motion(f.mesh);
    const auto format = restart_binding(Scheme::KineticEuler, true, true);
    const auto before = serialize_eqmom_restart(*f.mesh, f.state, format, &motion);
    const auto stamp = geometry_stamp(*f.mesh, motion);
    EqmomSolverOptions options{
        .scheme = Scheme::KineticEuler, .use_supplied_drift = true, .escape_policy = EqmomEscapePolicy::IntactBubbles};
    const auto unchanged = [&]
    {
        EXPECT_EQ(geometry_stamp(*f.mesh, motion), stamp);
        EXPECT_EQ(serialize_eqmom_restart(*f.mesh, f.state, format, &motion), before);
    };
    EXPECT_ANY_THROW((void) advance_eqmom_fixed(f.carrier, f.state, dt, options));
    unchanged();
    f.flux(2., 2.25);
    EXPECT_ANY_THROW((void) advance_eqmom_planar_ale(f.carrier, f.state, motion, 2.25, dt, options));
    unchanged();
    const auto reject = [&](std::string_view cap)
    {
        EXPECT_ANY_THROW(
            (void) advance_eqmom_planar_ale_with_escape(f.carrier, f.state, motion, 2.25, dt, cap, options));
        unchanged();
    };
    reject("");
    reject("zmin");
    options.use_supplied_drift = false;
    reject("zmax");
    options.use_supplied_drift = true;
    options.scheme = Scheme::NativeImplicit;
    reject("zmax");
    options.scheme = Scheme::KineticEuler;
    options.escape_policy = static_cast<EqmomEscapePolicy>(99);
    reject("zmax");
    options.escape_policy = EqmomEscapePolicy::CapillaryFree;
    reject("zmax");
    const auto& comm = *f.mesh->owned_cell_map()->getComm();
    if (comm.getSize() > 1)
    {
        // Without surface tension each policy is individually valid. Only rank agreement
        // can reject this configuration, including when the last owner is empty.
        Fixture mixed({0., 1., 2.}, false);
        set_top_donor(mixed, .5);
        mixed.flux(2., 2.25);
        EqmomPlanarMotion mixed_motion(mixed.mesh);
        const auto old_geometry = geometry_stamp(*mixed.mesh, mixed_motion);
        const auto old_state = serialize_eqmom_restart(*mixed.mesh, mixed.state, format, &mixed_motion);
        if (comm.getRank() != comm.getSize() - 1)
            options.escape_policy = EqmomEscapePolicy::IntactBubbles;
        EXPECT_ANY_THROW((void) advance_eqmom_planar_ale_with_escape(
            mixed.carrier, mixed.state, mixed_motion, 2.25, dt, "zmax", options));
        EXPECT_EQ(geometry_stamp(*mixed.mesh, mixed_motion), old_geometry);
        EXPECT_EQ(serialize_eqmom_restart(*mixed.mesh, mixed.state, format, &mixed_motion), old_state);
    }
}

TEST(LowMachEqmomPlanarALEAndRestartTest, IntactEscapeCannotBorrowIncomingWorkVolume)
{
    constexpr double target = 2.25;
    const Pivots atoms;
    for (const auto scheme : {Scheme::KineticEuler, Scheme::RealizableLinearSSPRK2, Scheme::TvdMc})
    {
        SCOPED_TRACE(static_cast<int>(scheme));
        const bool kinetic = scheme == Scheme::KineticEuler;
        Fixture f({0., 1., 2.}, true);
        check_ranks(*f.mesh, 2);
        for (std::size_t c = 0; c < f.state.cells.size(); ++c)
        {
            auto& cell = f.state.cells[c];
            const bool top = f.mesh->cell_centroid(static_cast<LO>(c)).z > 1.;
            if (top)
                cell = initial_cell(f.state.binding, 0.);
            cell.carrier_pressure_pa = top ? 4. : 24.;
            cell.advected_material_volume_m3 = top ? 0. : atoms.volume(t0, 24., true);
        }
        // The first stage fills the vacant top donor with a fraction of the 24 Pa stock.
        // At 4 Pa the next cap debit exceeds that entire carried W even with a legal CFL.
        // Simultaneous incoming volume must not make this donor feasible.
        const double second_fraction = kinetic ? 4. / 17. : 2. / 9.;
        EXPECT_GT(second_fraction * atoms.volume(t0, 4., true), atoms.volume(t0, 24., true));
        set_top_donor(f, kinetic ? 2. : 1.);
        f.flux(2., target, kinetic ? 2. : .5);
        EqmomPlanarMotion motion(f.mesh);
        const EqmomSolverOptions options{.scheme = scheme,
            .use_supplied_drift = true,
            .kinetic_cfl = .25,
            .max_substeps = 2,
            .escape_policy = EqmomEscapePolicy::IntactBubbles};
        auto format = restart_binding(scheme, true, true);
        format.escape_policy = options.escape_policy;
        const auto before = serialize_eqmom_restart(*f.mesh, f.state, format, &motion);
        const auto stamp = geometry_stamp(*f.mesh, motion);
        int local_overdraw = 0;
        try
        {
            (void) advance_eqmom_planar_ale_with_escape(f.carrier, f.state, motion, target, dt, "zmax", options);
            ADD_FAILURE() << "Accepted an intact outlet debit larger than its donor work volume.";
        }
        catch (const std::exception& error)
        {
            const std::string_view message{error.what()};
            local_overdraw = message.contains("Intact EQMOM outlet overdraws the donor work volume.");
            EXPECT_TRUE(local_overdraw || message.contains("another rank")) << message;
        }
        EXPECT_EQ(reduce(*f.mesh, Teuchos::REDUCE_SUM, local_overdraw), 1);
        EXPECT_EQ(geometry_stamp(*f.mesh, motion), stamp);
        EXPECT_EQ(serialize_eqmom_restart(*f.mesh, f.state, format, &motion), before);
    }
}

std::vector<EqmomSegmentSpec> overlap_piston_segments()
{
    std::vector segments{beta(0., 1., 2, 4), beta(1., 8., 2, 4), gamma(8.)};
    for (auto& segment : segments)
    {
        segment.coordinate = EqmomCoordinateKind::CubeRootPhysicalMass;
        segment.primary_nodes = 2;
    }
    return make_eqmom_overlapping_segments(std::move(segments), {.75, .75});
}

std::pair<double, double> ideal_piston_endpoint(double pressure, double temperature, double height_ratio)
{
    // For V_new = ratio * V_adv, solve n cv dT = -p_new dV with p_new V_new = n T_new.
    const double next_pressure = pressure * cv / ((cv + 1.) * height_ratio - 1.);
    return {next_pressure, temperature * height_ratio * next_pressure / pressure};
}

void check_overlap_piston_gcl(const EqmomMesh& mesh, const EqmomPlanarMotion& motion, double old_volume, double volume)
{
    EXPECT_EQ(motion.diagnostics().maximum_absolute_gcl_residual, 0.);
    for (std::size_t c = 0; c < mesh.num_owned_cells(); ++c)
    {
        const auto cell = static_cast<LO>(c);
        EXPECT_EQ(motion.old_cell_volumes()[c], old_volume);
        EXPECT_EQ(mesh.cell_volume(cell), volume);
        Sum swept;
        for (const auto face : mesh.faces(cell))
            swept += (mesh.owner_cell(face) == cell ? 1. : -1.) * motion.face_mesh_fluxes()[face];
        EXPECT_EQ(dt * swept.value(), volume - old_volume);
    }
}

TEST(LowMachEqmomPlanarALEAndRestartTest, OverlapPistonMovesConservativelyAndRestartsBitwise)
{
    constexpr double expansion = 1.125, compression = .875, relative_flux = .0625;
    constexpr std::array<std::size_t, 5> labels{0, 1, 1, 2, 2};
    constexpr std::array roots{.90625, .90625, 1.6875, 1.6875, 16.};
    constexpr std::array local{.90625, .125, .75, .1875, 14.5};
    // Both overlap bands start with different weights at the same physical mass.
    // The last atom resolves the omitted cubic kg stock.
    constexpr std::array counts{.25, .0625, .125, .03125, 0x1p-12};
    for (const auto scheme : planar_schemes)
        for (const int cells : {2, 1})
        {
            SCOPED_TRACE(static_cast<int>(scheme));
            SCOPED_TRACE(cells);
            const ArrReal edges = cells == 1 ? ArrReal{0., 1.} : ArrReal{0., 1., 2.};
            Fixture live(edges, false), resumed(edges, false);
            check_ranks(*live.mesh, cells);
            live.state.binding = binding(live.species_catalog, false, overlap_piston_segments());
            resumed.state.binding = binding(resumed.species_catalog, false, overlap_piston_segments());
            const auto& schema = *live.state.binding.schema;
            ASSERT_TRUE(schema.join_has_overlap(0));
            ASSERT_TRUE(schema.join_has_overlap(1));
            EqmomExpandedMoments expected{std::vector<double>(schema.total_moment_width())};
            std::array<double, 3> mass{};
            for (std::size_t i = 0; i < roots.size(); ++i)
            {
                mass[labels[i]] += counts[i] * roots[i] * roots[i] * roots[i];
                double value = counts[i];
                for (double& order : expected.segment(schema, labels[i]))
                {
                    order += value;
                    value *= local[i];
                }
            }
            EqmomSolverCell initial;
            initial.number = std::accumulate(counts.begin(), counts.end(), 0.);
            const double cell_mass = std::accumulate(mass.begin(), mass.end(), 0.);
            initial.species_moles = {cell_mass};
            initial.shape = eqmom_pack_moments(schema, initial.number, initial.species_moles, expected);
            initial.internal_energy_J = cell_mass * e0;
            initial.advected_material_volume_m3 = cell_mass * t0 / p0;
            initial.carrier_pressure_pa = p0;
            initial.temperature_seed_K = t0;
            std::ranges::fill(live.state.cells, initial);

            const double original_height = static_cast<double>(cells);
            const double expanded_height = expansion * original_height,
                         compressed_height = compression * original_height;
            const auto [p1, t1] = ideal_piston_endpoint(p0, t0, expansion);
            const auto [p2, t2] = ideal_piston_endpoint(p1, t1, compression / expansion);
            const auto format = restart_binding(scheme, true);
            EqmomPlanarMotion original_motion(live.mesh), resumed_motion(resumed.mesh);
            const auto check = [&](const Fixture& fixture, const EqmomPlanarMotion& motion,
                                   const EqmomAdvancementResult& result, double old_volume, double new_volume,
                                   double old_pressure, double old_temperature, double pressure, double temperature)
            {
                const auto& mesh = *fixture.mesh;
                check_overlap_piston_gcl(mesh, motion, old_volume, new_volume);
                EXPECT_FALSE(motion.has_active_trial());
                EXPECT_EQ(motion.snapshot().surface_elevation(), new_volume * cells);
                int local_packets = 0;
                for (const auto& face : result.owned_faces)
                    for (const auto* packet : {&face.forward, &face.backward})
                        if (packet->mass_kg > 0)
                        {
                            ++local_packets;
                            const double scale = packet->mass_kg / cell_mass;
                            EXPECT_EQ(packet->moments.moments.size(), expected.moments.size());
                            near(packet->species_moles.front(), packet->mass_kg, packet->mass_kg);
                            near(packet->internal_energy_J, packet->mass_kg * (e0 + cv * (old_temperature - t0)),
                                cell_mass * cv * t0);
                            for (std::size_t k = 0;
                                k < std::min(packet->moments.moments.size(), expected.moments.size()); ++k)
                                near(packet->moments.moments[k], scale * expected.moments[k], expected.moments[k]);
                        }
                EXPECT_EQ(reduce(mesh, Teuchos::REDUCE_SUM, local_packets), cells - 1);
                EXPECT_EQ(result.mechanical_work_J.size(), result.state.cells.size());
                for (std::size_t c = 0; c < result.state.cells.size(); ++c)
                {
                    const auto& cell = result.state.cells[c];
                    const double native = cell.species_moles.front();
                    const double scale = native / cell_mass;
                    const double advected = native * old_temperature / old_pressure;
                    const double final_volume = native * temperature / pressure;
                    near(cell.number, scale * initial.number, initial.number);
                    near(cell.advected_material_volume_m3, advected, advected);
                    near(cell.temperature_seed_K, temperature, t0);
                    near(cell.internal_energy_J, native * (e0 + cv * (temperature - t0)), cell_mass * cv * t0);
                    if (c < result.mechanical_work_J.size())
                        near(result.mechanical_work_J[c], -pressure * (final_volume - advected), p0 * advected);
                    const auto orders = expanded(result.state, cell);
                    EXPECT_EQ(orders.size(), expected.moments.size());
                    for (std::size_t k = 0; k < std::min(orders.size(), expected.moments.size()); ++k)
                        near(orders[k], scale * expected.moments[k], expected.moments[k]);
                }
                const auto report = report_eqmom_state(mesh, result.state);
                near(report.number, cells * initial.number, initial.number);
                near(report.mass_kg, cells * cell_mass, cell_mass);
                near(report.moment_mass_kg, cells * cell_mass, cell_mass);
                near(report.internal_energy_J, cells * cell_mass * (e0 + cv * (temperature - t0)), cell_mass * cv * t0);
                near(report.eos_volume_m3, cells * cell_mass * temperature / pressure,
                    initial.advected_material_volume_m3);
                ASSERT_EQ(report.segments.size(), mass.size());
                for (std::size_t label = 0; label < mass.size(); ++label)
                    near(report.segments[label].mass_kg, cells * mass[label], mass[label]);
            };

            const std::vector<double> expansion_pressure(live.state.cells.size(), p1);
            live.flux(original_height, expanded_height, relative_flux);
            auto first = advance_eqmom_planar_ale(live.carrier, live.state, original_motion, expanded_height, dt,
                {.scheme = scheme, .planar_carrier_pressures_pa = expansion_pressure});
            check(live, original_motion, first, 1., expansion, p0, t0, p1, t1);
            live.state = first.state;
            const auto saved = serialize_eqmom_restart(*live.mesh, live.state, format, &original_motion);
            restore_eqmom_restart(*resumed.mesh, saved, resumed.state, format, &resumed_motion);
            EXPECT_EQ(serialize_eqmom_restart(*resumed.mesh, resumed.state, format, &resumed_motion), saved);

            live.flux(expanded_height, compressed_height, -relative_flux);
            resumed.flux(expanded_height, compressed_height, -relative_flux);
            const std::vector<double> compression_pressure(live.state.cells.size(), p2);
            const auto receipts = step_receipt_bytes(first);
            const auto check_failed_pressure = [&](Fixture& fixture, EqmomPlanarMotion& motion)
            {
                std::vector invalid_pressure(fixture.state.cells.size(), p2);
                const auto& mesh = *fixture.mesh;
                const auto& comm = *mesh.owned_cell_map()->getComm();
                const bool corrupt = comm.getRank() == 0 && !invalid_pressure.empty();
                if (corrupt)
                    invalid_pressure.front() = 2 * fixture.state.binding.gas->bounds().maximum_pressure;
                EXPECT_EQ(reduce(mesh, Teuchos::REDUCE_SUM, static_cast<int>(corrupt)), 1);
                const auto stamp = geometry_stamp(mesh, motion);
                try
                {
                    (void) advance_eqmom_planar_ale(fixture.carrier, fixture.state, motion, compressed_height, dt,
                        {.scheme = scheme, .planar_carrier_pressures_pa = invalid_pressure});
                    ADD_FAILURE() << "Accepted an out-of-range pressure during overlap piston work.";
                }
                catch (const std::exception& error)
                {
                    const std::string_view context =
                        corrupt ? "could not locate a feasible temperature" : "pressure work and publication";
                    EXPECT_NE(std::string_view{error.what()}.find(context), std::string_view::npos) << error.what();
                }
                EXPECT_EQ(geometry_stamp(mesh, motion), stamp);
                EXPECT_EQ(serialize_eqmom_restart(mesh, fixture.state, format, &motion), saved);
            };
            // Apply the same trial history on both meshes. Rollback restores the
            // accepted geometry, but consumes a local trial epoch on each mesh.
            check_failed_pressure(live, original_motion);
            check_failed_pressure(resumed, resumed_motion);
            EXPECT_EQ(step_receipt_bytes(first), receipts);

            const auto uninterrupted = advance_eqmom_planar_ale(live.carrier, live.state, original_motion,
                compressed_height, dt, {.scheme = scheme, .planar_carrier_pressures_pa = compression_pressure});
            const std::vector<double> resumed_pressure(resumed.state.cells.size(), p2);
            const auto continued = advance_eqmom_planar_ale(resumed.carrier, resumed.state, resumed_motion,
                compressed_height, dt, {.scheme = scheme, .planar_carrier_pressures_pa = resumed_pressure});
            check(resumed, resumed_motion, continued, expansion, compression, p1, t1, p2, t2);
            EXPECT_EQ(step_receipt_bytes(uninterrupted), step_receipt_bytes(continued));
            EXPECT_EQ(serialize_eqmom_restart(*resumed.mesh, continued.state, format, &resumed_motion),
                serialize_eqmom_restart(*live.mesh, uninterrupted.state, format, &original_motion));
        }
}

TEST(LowMachEqmomPlanarALEAndRestartTest, ApplicationFilmHandoffCrossesBothWaysDuringMovingPistonCycle)
{
    constexpr double expanded_height = 1.125, compressed_height = .875;
    constexpr double moving_count = .125, anchor_count = 0x1p-12, anchor_kg = 4096., liquid_stock = 64.;
    constexpr double small = .875 * .875 * .875, large = 1.75 * 1.75 * 1.75;
    constexpr double original_kg = moving_count * small + anchor_count * anchor_kg;
    constexpr std::array crossing_mass{8049. / 10240., 5839. / 1280.};
    constexpr auto scheme = Scheme::KineticEuler;
    const auto film_catalog = std::make_shared<const SpeciesCatalog>(std::vector<SpeciesDefinition>{
        {species, "G", 1., {{"G", 1.}}, {SpeciesPhase::Dispersed, SpeciesPhase::Dissolved}}});
    Fixture live({0., 1.}, false), resumed({0., 1.}, false);
    check_ranks(*live.mesh, 1);
    for (auto* fixture : {&live, &resumed})
        fixture->state.binding = binding(film_catalog, false, overlap_piston_segments());
    const auto& schema = *live.state.binding.schema;
    ASSERT_TRUE(schema.has_overlap());
    const std::array pivots{QbmmAtom{moving_count, small}, QbmmAtom{anchor_count, anchor_kg}};
    for (auto& cell : live.state.cells)
    {
        cell = {};
        cell.species_moles = {original_kg};
        cell.number = moving_count + anchor_count;
        cell.shape = eqmom_migrate_mass_pivots(schema, cell.number, cell.species_moles, pivots);
        cell.internal_energy_J = original_kg * e0;
        cell.advected_material_volume_m3 = original_kg * t0 / p0;
        cell.temperature_seed_K = t0;
        cell.carrier_pressure_pa = p0;
    }
    struct Counterpart
    {
        double dissolved_moles = liquid_stock;
        double enthalpy_J = 0.;
        double resize_work_J = 0.;
        bool operator==(const Counterpart&) const = default;
    };
    std::vector<Counterpart> liquid(live.state.cells.size()), restored_liquid;
    const auto format = restart_binding(scheme, true);
    EqmomPlanarMotion live_motion(live.mesh), resumed_motion(resumed.mesh);

    // The application supplies frozen dissolved stock to the public MoM stage
    // and passes its accepted gas endpoint to the standalone planar transport.
    const auto advance = [&](Fixture& fixture, EqmomPlanarMotion& motion, std::vector<Counterpart>& counter,
                             double from_height, double to_height, double previous_pressure,
                             double previous_temperature, bool growth)
    {
        const auto [pressure, temperature] =
            ideal_piston_endpoint(previous_pressure, previous_temperature, to_height / from_height);
        auto trial_state = fixture.state;
        auto trial_counter = counter;
        bool source_accepted = true;
        std::string source_failure;
        for (std::size_t c = 0; c < trial_state.cells.size(); ++c)
        {
            auto& cell = trial_state.cells[c];
            auto& counterpart = trial_counter[c];
            const auto& gas_schema = *trial_state.binding.schema;
            CellSpeciesState stocks(gas_schema.catalog());
            stocks.dispersedPopulations = {{gas_schema.population(), cell.species_moles}};
            stocks.set_amount(gas_schema.catalog(), species, SpeciesPhase::Dissolved, counterpart.dissolved_moles);
            EqmomEventBatch batch;
            batch.family_fingerprint = gas_schema.fingerprint();
            batch.step_id = trial_state.step + 1;
            batch.start_time_s = trial_state.time_s;
            batch.duration_s = dt;
            batch.bulk_volume_m3 = from_height;
            const double displacement = growth ? large - small : small - large;
            const double equilibrium = counterpart.dissolved_moles - (1. + moving_count) * displacement;
            batch.film = EqmomImplicitFilm{species, 1., [equilibrium](const EqmomSecondaryPoint& node, std::uint32_t)
                { return EqmomFilmValues{node.physical_mass_kg < 32. ? 1. / dt : 0., 1., equilibrium}; }};
            const auto source = advance_eqmom_population(gas_schema, stocks, {cell.number, cell.shape}, batch);
            if (!source.accepted())
            {
                source_accepted = false;
                source_failure = source.diagnostic;
                break;
            }
            const auto& endpoint = *source.endpoint;
            const double after_kg = growth ? moving_count * large + anchor_count * anchor_kg : original_kg;
            const double original_native = cell.species_moles.front();
            const double native = endpoint.species.dispersedPopulations.front().amounts.front();
            const double change = native - original_native;
            near(native, after_kg, after_kg);
            near(change, moving_count * displacement, std::abs(moving_count * displacement));
            const double before_dissolved = counterpart.dissolved_moles;
            counterpart.dissolved_moles =
                endpoint.species.amount(gas_schema.catalog(), species, SpeciesPhase::Dissolved);
            near(counterpart.dissolved_moles, before_dissolved - moving_count * displacement, liquid_stock);
            near(native + counterpart.dissolved_moles, original_kg + liquid_stock, liquid_stock);
            EXPECT_EQ(source.crossings.size(), crossing_mass.size());
            for (std::size_t join = 0; join < std::min(source.crossings.size(), crossing_mass.size()); ++join)
            {
                const auto& receipt = source.crossings[join];
                const double transferred = growth && join == 0 ? moving_count : .5 * moving_count;
                near(growth ? receipt.forward_count : receipt.backward_count, transferred, moving_count);
                EXPECT_EQ(growth ? receipt.backward_count : receipt.forward_count, 0.);
                const auto& kg = growth ? receipt.left_incidence : receipt.right_incidence;
                EXPECT_EQ(kg.size(), 1u);
                if (!kg.empty())
                    near(kg.front(), transferred * crossing_mass[join], transferred * crossing_mass[join]);
            }
            near(endpoint.moments.segment(gas_schema, 0)[0], growth ? 0. : .5 * moving_count, moving_count);
            near(endpoint.moments.segment(gas_schema, 1)[0], .5 * moving_count, moving_count);
            near(endpoint.moments.segment(gas_schema, 2)[0], anchor_count + (growth ? .5 * moving_count : 0.),
                moving_count);

            // Account for the reference gas enthalpy and isothermal resize work
            // in the application before the separate mechanical piston advance.
            const double specific_energy = e0 + cv * (previous_temperature - t0);
            const double enthalpy = change * (specific_energy + previous_temperature);
            const double resize_volume = change * previous_temperature / previous_pressure;
            const double energy_before = cell.internal_energy_J + counterpart.enthalpy_J + counterpart.resize_work_J;
            counterpart.enthalpy_J -= enthalpy;
            counterpart.resize_work_J += previous_pressure * resize_volume;
            cell.internal_energy_J += enthalpy - previous_pressure * resize_volume;
            near(cell.internal_energy_J, native * specific_energy, native * cv * t0);
            near(cell.internal_energy_J + counterpart.enthalpy_J + counterpart.resize_work_J, energy_before,
                original_kg * cv * t0);
            cell.species_moles = endpoint.species.dispersedPopulations.front().amounts;
            cell.number = endpoint.population.number;
            cell.shape = endpoint.population.shape;
            cell.advected_material_volume_m3 = native * previous_temperature / previous_pressure;
        }
        const int failed = reduce(*fixture.mesh, Teuchos::REDUCE_SUM, static_cast<int>(!source_accepted));
        EXPECT_EQ(failed, 0) << source_failure;
        if (failed)
            return std::optional<EqmomAdvancementResult>{};

        fixture.flux(from_height, to_height);
        const std::vector<double> pressures(trial_state.cells.size(), pressure);
        auto moved = advance_eqmom_planar_ale(fixture.carrier, trial_state, motion, to_height, dt,
            {.scheme = scheme, .planar_carrier_pressures_pa = pressures});
        check_overlap_piston_gcl(*fixture.mesh, motion, from_height, to_height);
        for (const auto& face : moved.owned_faces)
        {
            EXPECT_EQ(face.forward.mass_kg, 0.);
            EXPECT_EQ(face.backward.mass_kg, 0.);
        }
        for (std::size_t c = 0; c < trial_state.cells.size(); ++c)
        {
            const auto& cell = moved.state.cells[c];
            const auto& handed_off = trial_state.cells[c];
            const double n = handed_off.species_moles.front();
            near(cell.number, handed_off.number, handed_off.number);
            near(cell.species_moles.front(), n, n);
            near(cell.temperature_seed_K, temperature, t0);
            near(cell.internal_energy_J - handed_off.internal_energy_J,
                -pressure * (n * temperature / pressure - handed_off.advected_material_volume_m3), n * cv * t0);
            const auto before_moments = expanded(trial_state, handed_off), after_moments = expanded(moved.state, cell);
            EXPECT_EQ(after_moments.size(), before_moments.size());
            for (std::size_t k = 0; k < std::min(after_moments.size(), before_moments.size()); ++k)
                near(after_moments[k], before_moments[k], before_moments[k]);
        }
        fixture.state = moved.state;
        counter = std::move(trial_counter);
        return std::optional{std::move(moved)};
    };
    ASSERT_TRUE(advance(live, live_motion, liquid, 1., expanded_height, p0, t0, true));
    const auto checkpoint = serialize_eqmom_restart(*live.mesh, live.state, format, &live_motion);
    const auto caller_checkpoint = liquid;
    restore_eqmom_restart(*resumed.mesh, checkpoint, resumed.state, format, &resumed_motion);
    restored_liquid = caller_checkpoint;
    EXPECT_EQ(serialize_eqmom_restart(*resumed.mesh, resumed.state, format, &resumed_motion), checkpoint);

    const auto [pressure, temperature] = ideal_piston_endpoint(p0, t0, expanded_height);
    const auto uninterrupted =
        advance(live, live_motion, liquid, expanded_height, compressed_height, pressure, temperature, false);
    const auto continued = advance(
        resumed, resumed_motion, restored_liquid, expanded_height, compressed_height, pressure, temperature, false);
    ASSERT_TRUE(uninterrupted);
    ASSERT_TRUE(continued);
    EXPECT_EQ(liquid, restored_liquid);
    EXPECT_EQ(step_receipt_bytes(*uninterrupted), step_receipt_bytes(*continued));
    EXPECT_EQ(serialize_eqmom_restart(*live.mesh, live.state, format, &live_motion),
        serialize_eqmom_restart(*resumed.mesh, resumed.state, format, &resumed_motion));
}

TEST(LowMachEqmomPlanarALEAndRestartTest, OverlapChainKeepsLabelsAcrossAdvectionAndV13Restart)
{
    constexpr double pi = std::numbers::pi, rate = .125, bulk_volume = 1.5 * pi;
    const auto ring = []
    {
        EqmomMesh::DistributionOptions distribution;
        distribution.allow_empty_partitions = true;
        return std::make_shared<EqmomMesh>(std::make_shared<EqmomMesh::Cylindrical>(Vec3D<ArrReal>{
                                               ArrReal{1., 2.}, ArrReal{0., pi, 2. * pi}, ArrReal{0., 1.}}),
            distribution);
    };
    Fixture live(ring(), false), resumed(ring(), false);
    check_ranks(*live.mesh, 2);

    // Root-mass bands [2,3], [3,4], and [4,5] touch. Each band's midpoint
    // carries unequal counts in the two possible labels.
    std::vector segments{beta(1., 27., 2, 4), beta(8., 64., 2, 4), beta(27., 125., 2, 4), gamma(64.)};
    for (auto& segment : segments)
    {
        segment.coordinate = EqmomCoordinateKind::CubeRootPhysicalMass;
        segment.primary_nodes = 2;
    }
    const auto prepare = [&](Fixture& fixture)
    {
        fixture.state.binding = binding(fixture.species_catalog, false, segments);
        for (const auto face : fixture.carrier.owned_face_ids())
        {
            if (!fixture.mesh->is_interior_face(face))
                continue;
            const auto center = fixture.mesh->face_centroid(face), area = fixture.mesh->face_area_vector(face);
            // Prescribe the same clockwise circulation rate at both periodic faces.
            fixture.carrier.set_owned_value(face, std::copysign(rate, center.y * area.x - center.x * area.y));
        }
        fixture.carrier.sync_ghosts();
    };
    prepare(live);
    prepare(resumed);
    const auto& schema = *live.state.binding.schema;
    ASSERT_EQ(schema.extra_scalar_count(), 18u);
    // The far Gamma atom supplies a resolved cubic residual for compact recovery.
    constexpr std::array<std::size_t, 7> labels{0, 1, 1, 2, 2, 3, 3};
    constexpr std::array roots{2.5, 2.5, 3.5, 3.5, 4.5, 4.5, 16.};
    constexpr std::array locals{.75, .25, .75, .25, .75, .5, 12.};
    constexpr std::array counts{0x1p-5, 0x1p-7, 0x1p-6, 0x1p-8, 0x1p-9, 0x1p-6, 0x1p-11};
    std::array<double, 4> mass{};
    EqmomExpandedMoments expected{std::vector<double>(schema.total_moment_width())};
    for (std::size_t a = 0; a < labels.size(); ++a)
    {
        mass[labels[a]] += counts[a] * roots[a] * roots[a] * roots[a];
        double moment = counts[a];
        for (double& value : expected.segment(schema, labels[a]))
        {
            value += moment;
            moment *= locals[a];
        }
    }
    EqmomSolverCell uniform;
    uniform.number = std::accumulate(counts.begin(), counts.end(), 0.);
    uniform.species_moles = {std::accumulate(mass.begin(), mass.end(), 0.)};
    uniform.shape = eqmom_pack_moments(schema, uniform.number, uniform.species_moles, expected);
    uniform.internal_energy_J = uniform.species_moles[0] * e0;
    uniform.advected_material_volume_m3 = uniform.species_moles[0] * t0 / p0;
    uniform.temperature_seed_K = t0;
    uniform.carrier_pressure_pa = p0;
    std::ranges::fill(live.state.cells, uniform);

    const EqmomSolverOptions options{.scheme = Scheme::KineticEuler};
    const auto format = restart_binding(options.scheme, true);
    EqmomPlanarMotion live_motion(live.mesh), resumed_motion(resumed.mesh);
    const auto first = advance_eqmom_planar_ale(live.carrier, live.state, live_motion, 1., dt, options);
    const auto saved = serialize_eqmom_restart(*live.mesh, first.state, format, &live_motion);
    const auto canonical = schema.canonical_bytes();
    ASSERT_EQ(word_at(saved, 8), 13u);
    ASSERT_EQ(word_at(saved, 24), canonical.size());
    EXPECT_TRUE(std::ranges::equal(std::span{saved}.subspan(32, canonical.size()), canonical));
    const auto local_epoch = resumed.mesh->geometry_epoch();
    restore_eqmom_restart(*resumed.mesh, saved, resumed.state, format, &resumed_motion);
    EXPECT_EQ(resumed.mesh->geometry_epoch(), local_epoch);
    EXPECT_EQ(
        archive_without_local_epoch(serialize_eqmom_restart(*resumed.mesh, resumed.state, format, &resumed_motion)),
        archive_without_local_epoch(saved));

    const auto uninterrupted = advance_eqmom_planar_ale(live.carrier, first.state, live_motion, 1., dt, options);
    const auto continued = advance_eqmom_planar_ale(resumed.carrier, resumed.state, resumed_motion, 1., dt, options);
    resumed.state = continued.state;
    const auto accepted = serialize_eqmom_restart(*resumed.mesh, resumed.state, format, &resumed_motion);
    EXPECT_EQ(
        archive_without_local_epoch(serialize_eqmom_restart(*live.mesh, uninterrupted.state, format, &live_motion)),
        archive_without_local_epoch(accepted));
    EXPECT_EQ(step_receipt_bytes(uninterrupted), step_receipt_bytes(continued));

    for (const auto* result : {&first, &continued})
    {
        int local_moving_faces = 0;
        const double fraction = dt * rate / bulk_volume;
        for (const auto& face : result->owned_faces)
            for (const auto* packet : {&face.forward, &face.backward})
                if (packet->mass_kg > 0)
                {
                    ++local_moving_faces;
                    near(packet->mass_kg, fraction * uniform.species_moles[0], fraction * uniform.species_moles[0]);
                    EXPECT_EQ(packet->moments.moments.size(), expected.moments.size());
                    const auto width = std::min(packet->moments.moments.size(), expected.moments.size());
                    for (std::size_t k = 0; k < width; ++k)
                        near(
                            packet->moments.moments[k], fraction * expected.moments[k], fraction * expected.moments[k]);
                }
        EXPECT_EQ(reduce(*live.mesh, Teuchos::REDUCE_SUM, local_moving_faces), 2);
        for (const auto& cell : result->state.cells)
        {
            const auto raw = expanded(result->state, cell);
            EXPECT_EQ(raw.size(), expected.moments.size());
            for (std::size_t k = 0; k < std::min(raw.size(), expected.moments.size()); ++k)
                near(raw[k], expected.moments[k], expected.moments[k]);
        }
    }
    const auto report = report_eqmom_state(*resumed.mesh, resumed.state);
    ASSERT_EQ(report.segments.size(), mass.size());
    for (std::size_t r = 0; r < mass.size(); ++r)
        near(report.segments[r].mass_kg, 2 * mass[r], 2 * mass[r]);

    // Write a valid archive with a different middle join. A single sender
    // presents the incompatible shard, including on an empty owner at four ranks.
    segments[2].lower_mass_kg = 3.25 * 3.25 * 3.25;
    EqmomSolverState changed{binding(live.species_catalog, false, segments)};
    EXPECT_NE(changed.binding.schema->fingerprint(), schema.fingerprint());
    EqmomSolverCell empty;
    empty.species_moles = {0.};
    empty.temperature_seed_K = t0;
    empty.carrier_pressure_pa = p0;
    const auto& changed_schema = *changed.binding.schema;
    empty.shape = eqmom_pack_moments(
        changed_schema, 0., empty.species_moles, {std::vector<double>(changed_schema.total_moment_width())});
    changed.cells.assign(live.mesh->num_owned_cells(), empty);
    const auto incompatible = serialize_eqmom_restart(*live.mesh, changed, format, &live_motion);
    const auto stamp = geometry_stamp(*resumed.mesh, resumed_motion);
    const auto& comm = *resumed.mesh->owned_cell_map()->getComm();
    const bool sender = comm.getRank() + 1 == comm.getSize();
    if (sender && comm.getSize() == 4)
        EXPECT_EQ(resumed.mesh->num_owned_cells(), 0u);
    try
    {
        restore_eqmom_restart(*resumed.mesh, sender ? incompatible : accepted, resumed.state, format, &resumed_motion);
        ADD_FAILURE() << "Accepted an archive with a different middle EQMOM join.";
    }
    catch (const std::exception& error)
    {
        if (sender)
            EXPECT_NE(
                std::string_view{error.what()}.find("canonical population schema differs"), std::string_view::npos);
    }
    EXPECT_EQ(serialize_eqmom_restart(*resumed.mesh, resumed.state, format, &resumed_motion), accepted);
    EXPECT_EQ(geometry_stamp(*resumed.mesh, resumed_motion), stamp);
}

std::vector<std::byte> archive_without_local_epoch(std::vector<std::byte> bytes)
{
    const std::size_t provider_size = 32 + word_at(bytes, 24);
    const std::size_t epoch = provider_size + 8 + word_at(bytes, provider_size) + 16;
    // In-memory restore advances the epoch to invalidate retained mesh views.
    set_word(bytes, epoch, 0);
    refresh_checksum(bytes);
    return bytes;
}

eqmom_restart_test::Seed use_restart_chain(Fixture& fixture, const eqmom_restart_test::Chain& chain)
{
    fixture.state.binding =
        binding(fixture.species_catalog, false, chain.segments(), eqmom_restart_test::mass_scale_kg, chain.versions());
    const auto& schema = *fixture.state.binding.schema;
    const auto seed = eqmom_restart_test::seed(schema);
    EqmomSolverCell cell;
    const double mass = seed.mass_kg();
    cell.species_moles = {mass};
    cell.number = seed.number;
    cell.shape = eqmom_pack_moments(schema, cell.number, cell.species_moles, seed.moments);
    cell.internal_energy_J = mass * e0;
    cell.advected_material_volume_m3 = mass * t0 / p0;
    cell.temperature_seed_K = t0;
    cell.carrier_pressure_pa = p0;
    std::ranges::fill(fixture.state.cells, cell);
    return seed;
}

TEST(LowMachEqmomPlanarALEAndRestartTest, NativeBeta1MovingCapV13ContinuationAndRollback)
{
    constexpr double expansion = 1.125, compression = .875, base_slip = .125;
    Fixture live({0., 1.}, false), resumed({0., 1.}, false);
    check_ranks(*live.mesh, 1);
    auto seed = use_restart_chain(live, {});
    use_restart_chain(resumed, {});
    const auto& schema = *live.state.binding.schema;
    ASSERT_EQ(schema.total_moment_width(), 14u);
    ASSERT_EQ(schema.extra_scalar_count(), 12u);
    for (std::size_t r = 0; r < 3; ++r)
    {
        ASSERT_TRUE(schema.segment_is_cubic_beta1(r));
        ASSERT_TRUE(schema.join_has_overlap(r));
        const auto specs = schema.segments();
        const double lower = std::cbrt(specs[r].lower_mass_kg);
        const double upper = std::cbrt(specs[r].upper_mass_kg);
        near((std::cbrt(specs[r + 1].lower_mass_kg) - lower) / (upper - lower), .75, 1.);
    }
    EqmomPlanarMotion live_motion(live.mesh), resumed_motion(resumed.mesh);
    auto format = restart_binding(Scheme::KineticEuler, true);
    format.transport_identity = "segment-dependent axial slip with zmax escape";
    const auto advance =
        [&](Fixture& fixture, EqmomPlanarMotion& motion, double old_height, double new_height, double pressure)
    {
        fixture.flux(old_height, new_height);
        const std::vector pressures(fixture.state.cells.size(), pressure);
        return advance_eqmom_planar_ale_with_escape(fixture.carrier, fixture.state, motion, new_height, dt, "zmax",
            {.scheme = Scheme::KineticEuler,
                .max_substeps = 1,
                .slip = [](const EqmomSlipSample& sample, const EqmomSolverCell&)
                { return EqmomVector{0., 0., base_slip * (1. + sample.point.segment_index)}; },
                .planar_carrier_pressures_pa = pressures});
    };
    const auto check = [&](const Fixture& fixture, const EqmomPlanarMotion& motion,
                           const EqmomPlanarEscapeResult& result, double old_height, double height, double old_pressure,
                           double old_temperature, double pressure, double temperature)
    {
        check_overlap_piston_gcl(*fixture.mesh, motion, old_height, height);
        EXPECT_EQ(result.advance.substep_durations_s, (std::vector<double>{dt}));
        EXPECT_EQ(reduce(*fixture.mesh, Teuchos::REDUCE_SUM, result.top_face_rows.size()), 1u);
        const auto report = report_eqmom_state(*fixture.mesh, result.advance.state);
        ASSERT_EQ(report.segments.size(), seed.segment_mass_kg.size());
        Sum escaped_mass, escaped_momentum;
        for (std::size_t r = 0; r < report.segments.size(); ++r)
        {
            const double speed = base_slip * (1. + r);
            const double fraction = dt * speed / old_height;
            auto stock = seed.moments.segment(schema, r);
            for (const auto row : result.top_face_rows)
            {
                const auto& packet = result.advance.owned_faces.at(row).forward;
                const auto actual = packet.moments.segment(schema, r);
                for (std::size_t k = 0; k < stock.size(); ++k)
                    near(actual[k], fraction * stock[k], fraction * stock[k]);
            }
            escaped_mass += fraction * seed.segment_mass_kg[r];
            escaped_momentum += fraction * seed.segment_mass_kg[r] * speed;
            seed.segment_mass_kg[r] *= 1. - fraction;
            near(report.segments[r].mass_kg, seed.segment_mass_kg[r], seed.segment_mass_kg[r]);
            ASSERT_EQ(report.segments[r].moments.size(), stock.size());
            for (std::size_t k = 0; k < stock.size(); ++k)
            {
                stock[k] *= 1. - fraction;
                near(report.segments[r].moments[k], stock[k], stock[k]);
            }
        }
        for (const auto row : result.top_face_rows)
        {
            const auto& packet = result.advance.owned_faces.at(row).forward;
            near(packet.species_moles.front(), escaped_mass.value(), escaped_mass.value());
            near(packet.mass_kg, escaped_mass.value(), escaped_mass.value());
            near(packet.momentum[2], escaped_momentum.value(), escaped_momentum.value());
            near(packet.drift_momentum[2], escaped_momentum.value(), escaped_momentum.value());
            near(packet.material_volume_m3, escaped_mass.value() * old_temperature / old_pressure,
                escaped_mass.value() * old_temperature / old_pressure);
        }
        near(report.mass_kg, seed.mass_kg(), seed.mass_kg());
        near(report.moment_mass_kg, seed.mass_kg(), seed.mass_kg());
        near(report.eos_volume_m3, seed.mass_kg() * temperature / pressure, seed.mass_kg() * t0 / p0);
        for (double work : result.advance.mechanical_work_J)
            near(work, seed.mass_kg() * cv * (temperature - old_temperature), seed.mass_kg() * cv * t0);
    };

    const auto [p1, t1] = ideal_piston_endpoint(p0, t0, expansion);
    const auto [p2, t2] = ideal_piston_endpoint(p1, t1, compression / expansion);
    const auto first = advance(live, live_motion, 1., expansion, p1);
    check(live, live_motion, first, 1., expansion, p0, t0, p1, t1);
    live.state = first.advance.state;
    const auto saved = serialize_eqmom_restart(*live.mesh, live.state, format, &live_motion);
    ASSERT_EQ(word_at(saved, 8), 13u);
    ASSERT_EQ(word_at(saved, 24), schema.canonical_bytes().size());
    EXPECT_TRUE(std::ranges::equal(std::span{saved}.subspan(32, word_at(saved, 24)), schema.canonical_bytes()));
    restore_eqmom_restart(*resumed.mesh, saved, resumed.state, format, &resumed_motion);
    EXPECT_EQ(serialize_eqmom_restart(*resumed.mesh, resumed.state, format, &resumed_motion), saved);

    for (const auto [fixture, motion] : {std::pair{&live, &live_motion}, std::pair{&resumed, &resumed_motion}})
    {
        const auto stamp = geometry_stamp(*fixture->mesh, *motion);
        try
        {
            (void) advance(
                *fixture, *motion, expansion, compression, 2 * fixture->state.binding.gas->bounds().maximum_pressure);
            ADD_FAILURE() << "Accepted an infeasible compression pressure after sample transport.";
        }
        catch (const std::exception& error)
        {
            const bool owns_cell = !fixture->state.cells.empty();
            const std::string_view reason =
                owns_cell ? "could not locate a feasible temperature" : "pressure work and publication";
            EXPECT_TRUE(std::string_view{error.what()}.contains(reason)) << error.what();
        }
        EXPECT_EQ(geometry_stamp(*fixture->mesh, *motion), stamp);
        EXPECT_EQ(serialize_eqmom_restart(*fixture->mesh, fixture->state, format, motion), saved);
    }
    const auto uninterrupted = advance(live, live_motion, expansion, compression, p2);
    const auto continued = advance(resumed, resumed_motion, expansion, compression, p2);
    check(resumed, resumed_motion, continued, expansion, compression, p1, t1, p2, t2);
    EXPECT_EQ(step_receipt_bytes(uninterrupted.advance), step_receipt_bytes(continued.advance));
    EXPECT_EQ(serialize_eqmom_restart(*resumed.mesh, continued.advance.state, format, &resumed_motion),
        serialize_eqmom_restart(*live.mesh, uninterrupted.advance.state, format, &live_motion));
}

TEST(LowMachEqmomPlanarALEAndRestartTest, V13RejectsNativeBeta1SchemaAndOmissionMismatches)
{
    using eqmom_restart_test::Basis;
    Fixture native({0., 1.}, false), legacy({0., 1.}, false), changed({0., 1.}, false);
    check_ranks(*native.mesh, 1);
    use_restart_chain(native, {});
    use_restart_chain(legacy, {.basis = Basis::CubicBeta2});
    use_restart_chain(changed, {.overlap_start = {.75, .8125, .75}});
    EqmomPlanarMotion native_motion(native.mesh), legacy_motion(legacy.mesh), changed_motion(changed.mesh);
    const auto format = restart_binding(Scheme::KineticEuler, true);
    const auto snapshot = [&](const Fixture& fixture, const EqmomPlanarMotion& motion)
    { return serialize_eqmom_restart(*fixture.mesh, fixture.state, format, &motion); };
    native.flux(1., 1.125);
    native.state = advance_eqmom_planar_ale(
        native.carrier, native.state, native_motion, 1.125, dt, {.scheme = Scheme::KineticEuler})
                       .state;
    const auto native_image = snapshot(native, native_motion);
    const auto legacy_image = snapshot(legacy, legacy_motion);
    const auto& comm = *native.mesh->owned_cell_map()->getComm();
    const auto reject =
        [&](Fixture& receiver, EqmomPlanarMotion& motion, std::span<const std::byte> bytes, std::string_view reason)
    {
        const auto before = snapshot(receiver, motion);
        const auto stamp = geometry_stamp(*receiver.mesh, motion);
        try
        {
            restore_eqmom_restart(*receiver.mesh, bytes, receiver.state, format, &motion);
            ADD_FAILURE() << "Accepted an incompatible v13 archive.";
        }
        catch (const std::exception& error)
        {
            EXPECT_TRUE(std::string_view{error.what()}.contains(reason) ||
                        std::string_view{error.what()}.contains("another rank"))
                << error.what();
        }
        EXPECT_EQ(geometry_stamp(*receiver.mesh, motion), stamp);
        EXPECT_EQ(snapshot(receiver, motion), before);
    };
    constexpr auto schema_mismatch = "canonical population schema differs";
    reject(native, native_motion, legacy_image, schema_mismatch);
    reject(legacy, legacy_motion, native_image, schema_mismatch);
    // A schema mismatch on a single sender also rejects on all ranks.
    const auto changed_image = snapshot(changed, changed_motion);
    reject(native, native_motion, comm.getRank() + 1 == comm.getSize() ? changed_image : native_image, schema_mismatch);

    const auto& schema = *native.state.binding.schema;
    for (std::size_t tag = 0; tag < 2; ++tag)
    {
        auto invalid = native_image;
        if (!native.state.cells.empty())
        {
            const auto config = 32 + word_at(invalid, 24);
            const auto row = config + 8 * 8 + word_at(invalid, config);
            const auto omission = row + 8 * (schema.catalog().species().size() + 2 + schema.extra_scalar_count() + tag);
            set_word(invalid, omission, schema.segments().size());
            refresh_checksum(invalid);
        }
        reject(native, native_motion, invalid, "omitted-segment tag");
    }

    Fixture hard_cubic({0., 1.}, false), hard_physical({0., 1.}, false);
    use_restart_chain(hard_cubic, {.overlap_start = {1., 1., 1.}});
    use_restart_chain(hard_physical, {.basis = Basis::PhysicalBeta1, .overlap_start = {1., 1., 1.}});
    EXPECT_EQ(hard_cubic.state.binding.schema->extra_scalar_count(),
        hard_physical.state.binding.schema->extra_scalar_count());
    EqmomPlanarMotion hard_cubic_motion(hard_cubic.mesh), hard_physical_motion(hard_physical.mesh);
    reject(hard_cubic, hard_cubic_motion, snapshot(hard_physical, hard_physical_motion), schema_mismatch);
}

TEST(LowMachEqmomPlanarALEAndRestartTest, V3PortableProcessAndInMemoryCheckpointContinueBitwise)
{
    namespace IO = Testing::QbmmRestart;
    const char* writer = std::getenv("SIMPLEFLUID_EQMOM_V13_WRITE");
    const char* reader = std::getenv("SIMPLEFLUID_EQMOM_V13_READ");
    for (const auto scheme : planar_schemes)
    {
        SCOPED_TRACE(static_cast<int>(scheme));
        constexpr double first = .875, second = 1.125;
        Fixture reference({0., 1.}, true), restored({0., 1.}, true);
        check_ranks(*reference.mesh, 1);
        (void) prepare_planar_birth(reference);
        (void) prepare_planar_birth(restored);
        EqmomPlanarMotion reference_motion(reference.mesh), restored_motion(restored.mesh);
        const auto format = restart_binding(scheme, true);
        const std::string shard = ".scheme" + std::to_string(static_cast<int>(scheme));
        const auto& comm = *reference.mesh->owned_cell_map()->getComm();
        const auto advance = [&](Fixture& fixture, EqmomPlanarMotion& motion, double from, double to, double pressure)
        {
            fixture.flux(from, to);
            const std::vector<double> pressures(fixture.state.cells.size(), pressure);
            return advance_eqmom_planar_ale(fixture.carrier, fixture.state, motion, to, dt,
                {.scheme = scheme, .planar_carrier_pressures_pa = pressures});
        };

        std::vector<std::byte> saved, expected, expected_receipts;
        if (reader)
        {
            saved = IO::read_restart(comm, reader, (shard + ".saved").c_str());
            expected = IO::read_restart(comm, reader, (shard + ".continued").c_str());
            expected_receipts = IO::read_restart(comm, reader, (shard + ".receipts").c_str());
        }
        else
        {
            reference.state = advance(reference, reference_motion, 1., first, 7.).state;
            const auto motion_checkpoint = reference_motion.snapshot();
            const auto state_checkpoint = reference.state;
            saved = serialize_eqmom_restart(*reference.mesh, reference.state, format, &reference_motion);
            const auto uninterrupted = advance(reference, reference_motion, first, second, 9.);
            expected = serialize_eqmom_restart(*reference.mesh, uninterrupted.state, format, &reference_motion);
            expected_receipts = step_receipt_bytes(uninterrupted);
            reference_motion.restore(motion_checkpoint);
            reference.state = state_checkpoint;
            const auto repeated = advance(reference, reference_motion, first, second, 9.);
            EXPECT_EQ(step_receipt_bytes(repeated), expected_receipts);
            EXPECT_EQ(archive_without_local_epoch(
                          serialize_eqmom_restart(*reference.mesh, repeated.state, format, &reference_motion)),
                archive_without_local_epoch(expected));
            if (writer)
            {
                IO::write_restart(comm, writer, (shard + ".saved").c_str(), saved);
                IO::write_restart(comm, writer, (shard + ".continued").c_str(), expected);
                IO::write_restart(comm, writer, (shard + ".receipts").c_str(), expected_receipts);
            }
        }
        restore_eqmom_restart(*restored.mesh, saved, restored.state, format, &restored_motion);
        EXPECT_EQ(serialize_eqmom_restart(*restored.mesh, restored.state, format, &restored_motion), saved);
        const auto resumed = advance(restored, restored_motion, first, second, 9.);
        EXPECT_EQ(step_receipt_bytes(resumed), expected_receipts);
        EXPECT_EQ(serialize_eqmom_restart(*restored.mesh, resumed.state, format, &restored_motion), expected);
    }
}

TEST(LowMachEqmomPlanarALEAndRestartTest, V13ChecksummedTamperingFailsCollectivelyWithoutChangingReceiver)
{
    Fixture live({0., 1.}, true);
    check_ranks(*live.mesh, 1);
    EqmomPlanarMotion moving(live.mesh);
    const auto format = restart_binding(Scheme::NativeImplicit, true);
    live.flux(1., .875);
    live.state = advance_eqmom_planar_ale(live.carrier, live.state, moving, .875, dt).state;
    auto bytes = serialize_eqmom_restart(*live.mesh, live.state, format, &moving);

    Fixture dest({0., 1.}, true);
    EqmomPlanarMotion stationary(dest.mesh);
    dest.flux(1., .9375);
    dest.state = advance_eqmom_planar_ale(dest.carrier, dest.state, stationary, .9375, dt).state;
    const auto initial = serialize_eqmom_restart(*dest.mesh, dest.state, format, &stationary);
    const auto stamp = geometry_stamp(*dest.mesh, stationary);
    ASSERT_GE(bytes.size(), 40u);
    EXPECT_EQ(word_at(bytes, 8), 13u);
    // Independent v13 wire contract for planar implicit transport with capillarity.
    EXPECT_EQ(word_at(bytes, 16), 0x0cu);
    const auto schema_bytes = live.state.binding.schema->canonical_bytes();
    constexpr std::size_t schema_offset = 32, segment_width = 36;
    ASSERT_EQ(word_at(bytes, 24), schema_bytes.size());
    ASSERT_TRUE(std::ranges::equal(
        std::span<const std::byte>{bytes}.subspan(schema_offset, schema_bytes.size()), schema_bytes));
    const std::size_t first_segment =
        schema_offset + schema_bytes.size() - live.state.binding.schema->segments().size() * segment_width;
    const std::size_t schema_end = schema_offset + schema_bytes.size();
    ASSERT_GE(bytes.size(), schema_end + 32);
    const auto config_length = word_at(bytes, schema_end);
    ASSERT_LE(config_length, bytes.size() - schema_end - 32);
    EXPECT_EQ(word_at(bytes, schema_end + 8), 0x0cu);
    const std::size_t partition_digest = schema_end + 8 + static_cast<std::size_t>(config_length);
    const std::size_t geometry_digest = partition_digest + 8;
    const auto& comm = *dest.mesh->owned_cell_map()->getComm();
    const bool corrupt = comm.getRank() + 1 == comm.getSize();
    if (comm.getSize() > 1 && corrupt)
        EXPECT_EQ(dest.mesh->num_owned_cells(), 0u);

    // Semantic mutations carry a valid checksum. The first segment's word offsets
    // are its lower bound, kernel kind, node count, order, law tag and coordinate.
    const std::array mutations{first_segment, first_segment + 16, first_segment + 20, first_segment + 24,
        first_segment + 28, first_segment + 32, std::size_t{16}, std::size_t{24}, partition_digest, geometry_digest,
        bytes.size() - 1};
    for (const std::size_t offset : mutations)
    {
        SCOPED_TRACE(offset);
        auto bad = bytes;
        if (corrupt)
        {
            bad.at(offset) ^= std::byte{1};
            if (offset != bad.size() - 1)
                refresh_checksum(bad);
        }
        EXPECT_ANY_THROW(restore_eqmom_restart(*dest.mesh, bad, dest.state, format, &stationary));
        EXPECT_TRUE(geometry_stamp(*dest.mesh, stationary) == stamp);
        EXPECT_TRUE(serialize_eqmom_restart(*dest.mesh, dest.state, format, &stationary) == initial);
    }

    // A rank with a real cell sends a corrupted omission tag. The other
    // archives remain valid and all receivers must roll back together.
    for (std::size_t tag = 0; tag < 2; ++tag)
    {
        auto bad = bytes;
        if (comm.getRank() == 0)
        {
            ASSERT_GT(dest.mesh->num_owned_cells(), 0u);
            const auto& schema = *live.state.binding.schema;
            const auto row = geometry_digest + 6 * 8;
            const auto offset = row + 8 * (schema.catalog().species().size() + 2 + schema.extra_scalar_count() + tag);
            ASSERT_LT(offset + 8, bad.size());
            set_word(bad, offset, schema.segments().size());
            refresh_checksum(bad);
        }
        EXPECT_ANY_THROW(restore_eqmom_restart(*dest.mesh, bad, dest.state, format, &stationary));
        EXPECT_TRUE(geometry_stamp(*dest.mesh, stationary) == stamp);
        EXPECT_TRUE(serialize_eqmom_restart(*dest.mesh, dest.state, format, &stationary) == initial);
    }
}

TEST(LowMachEqmomPlanarALEAndRestartTest, ValidV12IsRejectedCollectivelyBeforeMutation)
{
    Fixture receiver({0., 1.}, true);
    check_ranks(*receiver.mesh, 1);
    EqmomPlanarMotion motion(receiver.mesh);
    const auto format = restart_binding(Scheme::NativeImplicit, true);
    receiver.flux(1., .9375);
    receiver.state = advance_eqmom_planar_ale(receiver.carrier, receiver.state, motion, .9375, dt).state;
    const auto initial = serialize_eqmom_restart(*receiver.mesh, receiver.state, format, &motion);
    const auto geometry = geometry_stamp(*receiver.mesh, motion);

    constexpr auto hex = eqmom_test::planar_v12_hex;
    const auto digit = [](char ch) { return ch <= '9' ? ch - '0' : ch - 'a' + 10; };
    std::vector<std::byte> old;
    old.reserve(hex.size() / 2);
    for (std::size_t i = 0; i < hex.size(); i += 2)
        old.push_back(static_cast<std::byte>((digit(hex[i]) << 4) | digit(hex[i + 1])));
    ASSERT_EQ(word_at(old, 8), 12u);
    auto checksummed = old;
    refresh_checksum(checksummed);
    ASSERT_EQ(checksummed, old);
    const auto& comm = *receiver.mesh->owned_cell_map()->getComm();
    const auto& trial = comm.getRank() == 0 ? old : initial;
    try
    {
        restore_eqmom_restart(*receiver.mesh, trial, receiver.state, format, &motion);
        FAIL() << "Accepted a valid v12 archive after the public cutover.";
    }
    catch (const std::exception& error)
    {
        if (comm.getRank() == 0)
            EXPECT_NE(std::string_view{error.what()}.find("v12"), std::string_view::npos);
    }
    EXPECT_EQ(geometry_stamp(*receiver.mesh, motion), geometry);
    EXPECT_EQ(serialize_eqmom_restart(*receiver.mesh, receiver.state, format, &motion), initial);
}

std::array<double, 4> legacy_moments(std::span<const QbmmAtom> atoms)
{
    std::array<Sum, 4> sums;
    for (const auto atom : atoms)
    {
        double value = atom.count;
        for (auto& sum : sums)
        {
            sum += value;
            value *= atom.mass_over_scale;
        }
    }
    std::array<double, 4> moments{};
    std::ranges::transform(sums, moments.begin(), [](const Sum& sum) { return sum.value(); });
    return moments;
}

EqmomLegacyCell legacy_cell(std::span<const QbmmAtom> atoms, double scale, bool supply)
{
    const auto moments = legacy_moments(atoms);
    EqmomLegacyCell cell;
    cell.species_moles = {scale * moments[1]};
    cell.number = moments[0];
    cell.internal_energy_J = cell.species_moles[0] * e0;
    cell.shape = {moments[2], moments[3]};
    cell.velocity = {0., 0., -.25};
    cell.drift_velocity = EqmomVector{.125, 0., 0.};
    cell.temperature_seed_K = t0;
    cell.carrier_pressure_pa = p0;
    if (supply)
        cell.pivots.assign(atoms.begin(), atoms.end());
    Sum gas_volume;
    for (const auto atom : atoms)
        gas_volume += atom.count * sphere_volume(atom.mass_over_scale * scale, t0, p0, sigma0);
    cell.advected_material_volume_m3 = gas_volume.value();
    return cell;
}

TEST(LowMachEqmomPlanarALEAndRestartTest, MigrationPreservesDiscreteMomentsAndCapillaryGeometry)
{
    const auto mesh = mesh_with_edges({0., 1., 2.});
    check_ranks(*mesh, 2);
    const auto species_catalog = catalog();
    const QbmmPopulationSchema old(
        species_catalog, species_catalog->fingerprint(), population, phase(), 1., {{species, 1.}});
    for (const int cubic_bins : {0, 1, 2})
    {
        SCOPED_TRACE(cubic_bins);
        // Keep the two cubic abscissae well separated for this positive
        // migration fixture. The pointwise mass and weight gates stay fixed.
        const std::array atoms{QbmmAtom{.5, cubic_bins ? .25 : 1.5}, QbmmAtom{.25, 2.5}};
        const auto exact = legacy_moments(atoms);
        const auto oracle_cell = legacy_cell(atoms, 1., true);
        for (const bool together : {false, true})
            for (const bool supplied : {false, true})
            {
                SCOPED_TRACE(together);
                SCOPED_TRACE(supplied);
                auto segments =
                    together ? std::vector{beta(1., 3., 2, 5), gamma(3.)} : std::vector{beta(1., 2.), gamma(2.)};
                if (cubic_bins > 0)
                {
                    segments.front().lower_mass_kg = 0.;
                    segments.front().primary_nodes = 2;
                    segments.front().coordinate = EqmomCoordinateKind::CubeRootPhysicalMass;
                }
                if (cubic_bins == 2)
                {
                    segments.back().primary_nodes = 2;
                    segments.back().coordinate = EqmomCoordinateKind::CubeRootPhysicalMass;
                }
                const auto target = binding(species_catalog, true, std::move(segments), .5);
                const std::vector input(mesh->num_owned_cells(), legacy_cell(atoms, 1., supplied));
                EqmomSolverState migrated;
                ASSERT_NO_THROW(migrated = migrate_qbmm_to_eqmom(*mesh, old, input, target));
                const auto report = report_eqmom_state(*mesh, migrated);
                near(report.number, 2. * exact[0], exact[0]);
                near(report.mass_kg, 2. * exact[1], exact[1]);
                near(report.internal_energy_J, 2. * oracle_cell.internal_energy_J, exact[1] * cv * t0);
                near(report.eos_volume_m3, 2. * oracle_cell.advected_material_volume_m3,
                    oracle_cell.advected_material_volume_m3);
                if (together)
                    EXPECT_EQ(report.segments.front().status_counts[3], 2u);
                else
                {
                    EXPECT_EQ(report.segments.front().status_counts[1], 2u);
                    EXPECT_EQ(report.segments.back().status_counts[1], 2u);
                }
                for (const auto& c : migrated.cells)
                {
                    near(c.temperature_seed_K, t0, t0);
                    near(c.advected_material_volume_m3, oracle_cell.advected_material_volume_m3,
                        oracle_cell.advected_material_volume_m3);
                    ASSERT_TRUE(c.drift_velocity.has_value());
                    near(c.velocity.z, -.25, .25);
                    near(c.drift_velocity->x, .125, .125);
                    const auto m = eqmom_unpack_moments(*target.schema, c.number, c.species_moles, c.shape);
                    const auto rule =
                        build_eqmom_quadrature(*target.schema, m, invert_eqmom_moments(*target.schema, m));
                    ASSERT_EQ(rule.points.size(), atoms.size());
                    std::vector<QbmmAtom> represented;
                    for (const auto& point : rule.points)
                        represented.push_back({point.weight, point.physical_mass_kg});
                    const auto recovered = legacy_moments(represented);
                    for (std::size_t k = 0; k < recovered.size(); ++k)
                        near(recovered[k], exact[k], exact[k]);
                }
            }
    }
}

TEST(LowMachEqmomPlanarALEAndRestartTest, MigrationPlacesAnExactSharedCutInTheRightCubicPair)
{
    const auto mesh = mesh_with_edges({0., 1., 2.});
    check_ranks(*mesh, 2);
    const auto species_catalog = catalog();
    constexpr double old_scale = .5;
    const QbmmPopulationSchema old(
        species_catalog, species_catalog->fingerprint(), population, phase(), old_scale, {{species, 1.}});
    constexpr std::array atoms{QbmmAtom{.5, 2.}, QbmmAtom{.25, 128.}};
    auto cubic = beta(1., 125., 2, 3);
    cubic.coordinate = EqmomCoordinateKind::CubeRootPhysicalMass;
    const auto target = binding(species_catalog, false, {beta(0., 1.), cubic}, 2.);
    // The legacy coordinates describe kg masses 1 and 64. On the right
    // cube-root interval [1,5], their local coordinates are 0 and 3/4.
    const auto before = legacy_cell(atoms, old_scale, true);
    const std::vector<EqmomLegacyCell> input(mesh->num_owned_cells(), before);
    const auto migrated = migrate_qbmm_to_eqmom(*mesh, old, input, target);
    const auto report = report_eqmom_state(*mesh, migrated);
    near(report.mass_kg, 33., 33.);
    near(report.moment_mass_kg, 33., 33.);
    EXPECT_EQ(report.segments[1].status_counts[3], 2u);
    for (const auto& cell : migrated.cells)
    {
        const auto moments = eqmom_unpack_moments(*target.schema, cell.number, cell.species_moles, cell.shape);
        const auto left = moments.segment(*target.schema, 0);
        EXPECT_TRUE(std::ranges::all_of(left, [](double m) { return m == 0.; }));
        const auto right = moments.segment(*target.schema, 1);
        near(right[0], .75, .75);
        for (std::size_t k = 1; k < right.size(); ++k)
        {
            const double expected = .25 * std::pow(.75, k);
            near(right[k], expected, expected);
        }
        const auto fit = invert_eqmom_moments(*target.schema, moments);
        ASSERT_EQ(fit.segments[1].status, EqmomInversionStatus::AtomicPair);
        const auto rule = build_eqmom_quadrature(*target.schema, moments, fit);
        ASSERT_EQ(rule.points.size(), 2u);
        EXPECT_EQ(rule.points[0].segment_index, 1u);
        EXPECT_EQ(rule.points[0].local_coordinate, 0.);
        EXPECT_EQ(rule.points[0].physical_mass_kg, 1.);
        near(rule.points[1].physical_mass_kg, 64., 64.);
        near(rule.points[0].weight, .5, .5);
        near(rule.points[1].weight, .25, .25);
    }
}

TEST(LowMachEqmomPlanarALEAndRestartTest, MigrationRejectsSingleRankCapacityFailureAndAmbiguousBoundary)
{
    const auto mesh = mesh_with_edges({0., 1., 2.});
    check_ranks(*mesh, 2);
    const auto species_catalog = catalog();
    const QbmmPopulationSchema old(
        species_catalog, species_catalog->fingerprint(), population, phase(), 1., {{species, 1.}});
    constexpr std::array pair{QbmmAtom{.5, 1.5}, QbmmAtom{.25, 2.5}};
    constexpr std::array single{QbmmAtom{1., 1.5}};
    const auto target = binding(species_catalog, true, {beta(1., 3.), gamma(3.)});
    std::vector<EqmomLegacyCell> input;
    for (std::size_t c = 0; c < mesh->num_owned_cells(); ++c)
        input.push_back(mesh->cell_centroid(static_cast<LO>(c)).z < 1. ? legacy_cell(pair, 1., true)
                                                                       : legacy_cell(single, 1., true));
    EXPECT_ANY_THROW((void) migrate_qbmm_to_eqmom(*mesh, old, input, target));

    // The rounded product is the target boundary, while its exact binary64
    // two-product residual places it on the upper side. Rescaling to 1 kg
    // would erase that ownership evidence.
    constexpr double scale = .1;
    const QbmmPopulationSchema ambiguous(
        species_catalog, species_catalog->fingerprint(), population, phase(), scale, {{species, 1.}});
    const auto bounded = binding(species_catalog, true, {beta(.25, 1.), beta(1., 2., 2, 5)});
    constexpr std::array edge{QbmmAtom{1., 10.}};
    constexpr std::array interior{QbmmAtom{1., 12.5}};
    EXPECT_GT(std::fma(edge.front().mass_over_scale, scale, -1.), 0.);
    input.clear();
    for (std::size_t c = 0; c < mesh->num_owned_cells(); ++c)
        input.push_back(mesh->cell_centroid(static_cast<LO>(c)).z < 1. ? legacy_cell(edge, scale, true)
                                                                       : legacy_cell(interior, scale, true));
    EXPECT_ANY_THROW((void) migrate_qbmm_to_eqmom(*mesh, ambiguous, input, bounded));
}

TEST(LowMachEqmomPlanarALEAndRestartTest, CollectiveReportMatchesDiscreteSphericalOracleOnEmptyOwnerLayout)
{
    Fixture f({0., 1.}, true);
    check_ranks(*f.mesh, 1);
    const Pivots atoms;
    const double gas_volume = atoms.volume(t0, p0, true);
    const double area = atoms.area(t0, p0, true);
    for (auto& c : f.state.cells)
        c.advected_material_volume_m3 = .75 * gas_volume;
    const auto report = report_eqmom_state(*f.mesh, f.state);
    ASSERT_EQ(report.segments.size(), 3u);
    EXPECT_EQ(report.segments[0].status_counts[1], 1u); // Dirac
    EXPECT_EQ(report.segments[1].status_counts[3], 1u); // AtomicPair
    EXPECT_EQ(report.segments[2].status_counts[2], 1u); // EndpointDirac
    const std::array expected{atoms.number[0], atoms.number[1] + atoms.number[2], atoms.number[3]};
    Sum area_sum;
    for (std::size_t r = 0; r < expected.size(); ++r)
    {
        near(report.segments[r].moments.front(), expected[r], expected[r]);
        near(report.segments[r].number, expected[r], expected[r]);
        EXPECT_LE(report.segments[r].maximum_relative_residual, relative_tolerance);
        area_sum += report.segments[r].area_m2;
    }
    ASSERT_EQ(report.species_moles.size(), 1u);
    near(report.species_moles.front(), atoms.total_mass(), atoms.total_mass());
    near(report.number, atoms.total_number(), atoms.total_number());
    near(report.internal_energy_J, e0 * atoms.total_mass(), cv * t0 * atoms.total_mass());
    near(report.advected_material_volume_m3, .75 * gas_volume, gas_volume);
    near(report.eos_volume_m3, gas_volume, gas_volume);
    near(area_sum.value(), area, area);
    double margin = 1.;
    for (const double mass : atoms.mass)
    {
        const double volume = sphere_volume(mass, t0, p0, sigma0);
        const double q = mass * t0 / volume;
        margin = std::min(margin, 1. - (q - p0) / (3. * q));
    }
    near(report.minimum_stability_margin, margin, margin);
    ASSERT_EQ(report.owned_cells.size(), f.mesh->num_owned_cells());
    for (const auto& c : report.owned_cells)
    {
        near(c.temperature_K, t0, t0);
        near(c.volume_defect_m3, .25 * gas_volume, gas_volume);
        ASSERT_EQ(c.segments.size(), 3u);
        near(c.segments[2].geometry.number_density, atoms.number.back(), atoms.number.back());
        EXPECT_NEAR(c.segments[2].moments.at(1), 0., relative_tolerance * atoms.number.back());
    }
}
} // namespace
} // namespace SimpleFluid::Reacting
