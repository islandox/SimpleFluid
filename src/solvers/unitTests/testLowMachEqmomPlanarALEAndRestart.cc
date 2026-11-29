/** Independent public-ABI oracles for planar EQMOM, portable state, and collective reporting. */
#include "geometry/mesh/MultiRegionMesh.hh"
#include "solvers/LowMachEqmom.hh"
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
#include <tuple>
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
constexpr std::array planar_schemes{Scheme::NativeImplicit, Scheme::RealizableLinearSSPRK2, Scheme::TvdMc};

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
    EXPECT_EQ(ranks, expected ? std::stoi(expected) : 1);
    const int empty = reduce(mesh, Teuchos::REDUCE_SUM, static_cast<int>(mesh.num_owned_cells() == 0));
    EXPECT_EQ(empty, std::max(0, ranks - columns));
    EXPECT_EQ(reduce(mesh, Teuchos::REDUCE_SUM, static_cast<int>(mesh.num_owned_cells())), columns);
    testing::Test::RecordProperty("actual_mpi_ranks", ranks);
    testing::Test::RecordProperty("empty_owners", empty);
}

std::shared_ptr<EqmomMesh> mesh_with_edges(ArrReal edges)
{
    const int ranks = Tpetra::getDefaultComm()->getSize();
    EqmomMesh::DistributionOptions distribution;
    distribution.allow_empty_partitions = true;
    distribution.orthogonal_partitions = std::array<std::size_t, 3>{1, 1, static_cast<std::size_t>(ranks)};
    return std::make_shared<EqmomMesh>(
        std::make_shared<EqmomMesh::Cartesian>(Vec3D<ArrReal>{ArrReal{0., 1.}, ArrReal{0., 1.}, std::move(edges)}),
        distribution);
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
    std::vector<EqmomSegmentSpec> segments = {beta(1., 2.), beta(2., 4., 2, 5), gamma(4.)}, double scale = 1.)
{
    const auto upper = std::isfinite(segments.back().upper_mass_kg) ? EqmomUpperBoundaryPolicy::FiniteOutletRequired
                                                                    : EqmomUpperBoundaryPolicy::Unbounded;
    const auto lower = segments.front().lower_mass_kg > 0 ? EqmomLowerBoundaryPolicy::ClosedPhysicalMinimum
                                                          : EqmomLowerBoundaryPolicy::OpenZero;
    EqmomSolverBinding value;
    value.schema = std::make_shared<const EqmomPopulationSchema>(species_catalog, species_catalog->fingerprint(),
        population, phase(), scale, std::vector<EqmomMassFraction>{{species, 1.}}, std::move(segments), lower, upper);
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

EqmomSolverCell initial_cell(const EqmomSolverBinding& family, double scale = 1.)
{
    const Pivots atoms;
    EqmomExpandedMoments moments{std::vector<double>(family.schema->total_moment_width())};
    for (std::size_t i = 0; i < atoms.mass.size(); ++i)
    {
        const auto r = family.schema->owning_segment(atoms.mass[i]).value();
        const double y =
            (atoms.mass[i] - family.schema->segments()[r].lower_mass_kg) / family.schema->segment_width_kg(r);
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
    for (const bool capillary : {false, true})
        for (const auto scheme : planar_schemes)
            for (const double ratio : {.875, 1.125})
            {
                SCOPED_TRACE(capillary);
                SCOPED_TRACE(static_cast<unsigned>(scheme));
                SCOPED_TRACE(ratio);
                Fixture f({0., 1.}, capillary);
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
                        mesh_sweeps += (f.mesh->owner_cell(face) == cell ? 1. : -1.) * motion.face_mesh_fluxes()[face];
                    near(dt * mesh_sweeps.value(), ratio - 1., ratio);
                    near(result.state.cells[c].temperature_seed_K, work_temperature(pressure), t0);
                    near(result.mechanical_work_J[c], -pressure * volume_change, pressure * old_volume);
                    near(result.state.cells[c].internal_energy_J - f.state.cells[c].internal_energy_J,
                        -pressure * volume_change, pressure * old_volume);
                }
                if (scheme != Scheme::NativeImplicit)
                    EXPECT_EQ(result.euler_stages, 2u);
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

TEST(LowMachEqmomPlanarALEAndRestartTest, MovingKineticRejectsBeforePublishingGeometry)
{
    Fixture f({0., 1.}, false);
    check_ranks(*f.mesh, 1);
    EqmomPlanarMotion motion(f.mesh);
    const auto epoch = f.mesh->geometry_epoch();
    EqmomSolverOptions opts;
    opts.scheme = Scheme::KineticEuler;
    f.flux(1., .875);
    EXPECT_ANY_THROW((void) advance_eqmom_planar_ale(f.carrier, f.state, motion, .875, dt, opts));
    EXPECT_EQ(f.mesh->geometry_epoch(), epoch);
    EXPECT_FALSE(motion.has_active_trial());
    near(motion.snapshot().surface_elevation(), 1., 1.);
}

TEST(LowMachEqmomPlanarALEAndRestartTest, FixedV12RestartsAllTransportSchemesAndContinues)
{
    for (const auto scheme :
        {Scheme::NativeImplicit, Scheme::KineticEuler, Scheme::RealizableLinearSSPRK2, Scheme::TvdMc})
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

TEST(LowMachEqmomPlanarALEAndRestartTest, PlanarV12RestoresFreshMotionAndContinues)
{
    for (const auto scheme : planar_schemes)
    {
        SCOPED_TRACE(static_cast<unsigned>(scheme));
        constexpr double first = 1.875, second = 2.125, relative = .0625;
        Fixture live({0., 1., 2.}, true);
        check_ranks(*live.mesh, 2);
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
        near(restored_motion.snapshot().surface_elevation(), first, first);
        live.flux(first, second, relative);
        restored.flux(first, second, relative);
        const auto a = advance_eqmom_planar_ale(live.carrier, live.state, live_motion, second, dt, opts);
        const auto b = advance_eqmom_planar_ale(restored.carrier, restored.state, restored_motion, second, dt, opts);
        compare_state(a.state, b.state);
        compare_receipts(a, b);
        for (std::size_t i = 0; i < a.mechanical_work_J.size(); ++i)
            near(a.mechanical_work_J[i], b.mechanical_work_J[i], p0 * Pivots{}.volume(t0, p0, true));
        near(restored_motion.snapshot().surface_elevation(), second, second);
    }
}

void set_word(std::vector<std::byte>& bytes, std::size_t offset, std::uint64_t word)
{
    for (std::size_t k = 0; k < 8; ++k)
        bytes.at(offset + k) = static_cast<std::byte>((word >> (8 * k)) & 255);
}

std::uint64_t word_at(std::span<const std::byte> bytes, std::size_t offset)
{
    std::uint64_t word = 0;
    for (std::size_t k = 0; k < 8; ++k)
        word |= std::to_integer<std::uint64_t>(bytes[offset + k]) << (8 * k);
    return word;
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

TEST(LowMachEqmomPlanarALEAndRestartTest, V12ChecksummedTamperingFailsCollectivelyWithoutChangingReceiver)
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
    EXPECT_EQ(word_at(bytes, 8), 12u);
    const auto schema_bytes = live.state.binding.schema->canonical_bytes();
    constexpr std::size_t schema_offset = 32, segment_width = 32;
    ASSERT_EQ(word_at(bytes, 24), schema_bytes.size());
    ASSERT_TRUE(std::ranges::equal(
        std::span<const std::byte>{bytes}.subspan(schema_offset, schema_bytes.size()), schema_bytes));
    const std::size_t first_segment =
        schema_offset + schema_bytes.size() - live.state.binding.schema->segments().size() * segment_width;
    const std::size_t schema_end = schema_offset + schema_bytes.size();
    ASSERT_GE(bytes.size(), schema_end + 32);
    const auto config_length = word_at(bytes, schema_end);
    ASSERT_LE(config_length, bytes.size() - schema_end - 32);
    const std::size_t partition_digest = schema_end + 8 + static_cast<std::size_t>(config_length);
    const std::size_t geometry_digest = partition_digest + 8;
    const auto& comm = *dest.mesh->owned_cell_map()->getComm();
    const bool corrupt = comm.getRank() + 1 == comm.getSize();
    if (comm.getSize() > 1 && corrupt)
        EXPECT_EQ(dest.mesh->num_owned_cells(), 0u);

    // Semantic mutations carry a valid checksum. The first segment's word offsets
    // are its lower bound, kind, primary count, order, and physical law tag.
    const std::array mutations{first_segment, first_segment + 16, first_segment + 20, first_segment + 24,
        first_segment + 28, std::size_t{16}, std::size_t{24}, partition_digest, geometry_digest, bytes.size() - 1};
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
    constexpr std::array atoms{QbmmAtom{.5, 1.5}, QbmmAtom{.25, 2.5}};
    const auto exact = legacy_moments(atoms);
    const auto oracle_cell = legacy_cell(atoms, 1., true);
    for (const bool together : {false, true})
        for (const bool supplied : {false, true})
        {
            SCOPED_TRACE(together);
            SCOPED_TRACE(supplied);
            const auto target = binding(species_catalog, true,
                together ? std::vector{beta(1., 3., 2, 5), gamma(3.)} : std::vector{beta(1., 2.), gamma(2.)}, .5);
            const std::vector input(mesh->num_owned_cells(), legacy_cell(atoms, 1., supplied));
            const auto migrated = migrate_qbmm_to_eqmom(*mesh, old, input, target);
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
                const auto rule = build_eqmom_quadrature(*target.schema, m, invert_eqmom_moments(*target.schema, m));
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
