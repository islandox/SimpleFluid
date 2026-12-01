/** Celata sample and supplied-family transport on the prescribed planar EQMOM path. */
#include "solvers/LowMachQbmmCelata2007Slip.hh"
#include "utils/testing_environment.hh"

#include <Teuchos_CommHelpers.hpp>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <numbers>
#include <numeric>
#include <stdexcept>

namespace SimpleFluid::Reacting
{
namespace
{
using LO = LowMachMixtureSolver::Pack::local_ordinal_type;
using Scheme = EqmomTransportScheme;
using RadiusMode = Celata2007FamilyRadiusMode;

const auto environment = testing::AddGlobalTestEnvironment(new utils_test::KokkosEnvironment);
constexpr double p0 = 101325., t0 = 330., gas_constant = 8.31446261815324, cv = 20., u0 = -200.;
constexpr double rho_l = 998., viscosity = .001, tension = .072, gravity = 9.81, dt = .125;
constexpr std::array radii{.0008, .0016}, count{30000., 10000.};
constexpr std::array molar_mass{.028, .032}, mass_fraction{.7, .3};
constexpr double moles_per_kg = mass_fraction[0] / molar_mass[0] + mass_fraction[1] / molar_mass[1];
constexpr double rho_g = p0 / (moles_per_kg * gas_constant * t0);
constexpr std::size_t layers = 4, moment_width = 3;
constexpr double depth = 1. / layers, first_surface = 1.0625;
constexpr char cap[] = "zmax";
const Celata2007EqmomLiquidProperties liquid{Celata2007LiquidProperties{rho_l, viscosity, tension}};

constexpr double sphere_volume(double radius)
{
    return (4. * std::numbers::pi / 3.) * radius * radius * radius;
}

constexpr double mass_scale = rho_g * sphere_volume(radii[0]);

double terminal_speed(double radius)
{
    // Solve the force balance in speed space, directly using the two branches of the drag correlation.
    const double reynolds_per_speed = 2. * rho_l * radius / viscosity;
    const double eo = 4. * gravity * radius * radius * (rho_l - rho_g) / tension;
    const double deform = 8. * eo / (3. * (eo + 4.));
    const double target = 8. * radius * gravity / 3.;
    double lower = 0., upper = 2.;
    for (int i = 0; i < 56; ++i)
    {
        const double speed = std::midpoint(lower, upper);
        const double spherical =
            24. * (1. + .15 * std::pow(reynolds_per_speed * speed, .687)) * speed / reynolds_per_speed;
        if (std::max(spherical, deform * speed * speed) < target)
            lower = speed;
        else
            upper = speed;
    }
    return std::midpoint(lower, upper);
}

void near(double actual, double expected, double scale)
{
    EXPECT_NEAR(actual, expected, 3e-9 * std::abs(scale));
}

struct Stock
{
    std::array<double, radii.size() * moment_width> moments{};
    std::array<double, molar_mass.size()> moles{};
    double mass = 0., energy = 0., volume = 0.;

    Stock& operator+=(const Stock& rhs)
    {
        for (std::size_t k = 0; k < moments.size(); ++k)
            moments[k] += rhs.moments[k];
        for (std::size_t s = 0; s < moles.size(); ++s)
            moles[s] += rhs.moles[s];
        mass += rhs.mass;
        energy += rhs.energy;
        volume += rhs.volume;
        return *this;
    }
};

Stock atoms(const std::array<double, radii.size()>& weights)
{
    Stock stock;
    for (std::size_t r = 0; r < radii.size(); ++r)
    {
        // The two Beta intervals are [.5, 2] and [2, 10] in units of the small atom's mass.
        const double coordinate = r == 0 ? 1. / 3. : 3. / 4.;
        double moment = weights[r];
        for (std::size_t k = 0; k < moment_width; ++k)
        {
            stock.moments[r * moment_width + k] = moment;
            moment *= coordinate;
        }
        stock.volume += weights[r] * sphere_volume(radii[r]);
    }
    stock.mass = rho_g * stock.volume;
    for (std::size_t s = 0; s < stock.moles.size(); ++s)
        stock.moles[s] = stock.mass * mass_fraction[s] / molar_mass[s];
    stock.energy = stock.mass * moles_per_kg * u0;
    return stock;
}

void check_stock(const Stock& actual, const Stock& expected, const Stock& scale)
{
    for (std::size_t k = 0; k < expected.moments.size(); ++k)
        near(actual.moments[k], expected.moments[k], scale.moments[k]);
    for (std::size_t s = 0; s < expected.moles.size(); ++s)
        near(actual.moles[s], expected.moles[s], scale.moles[s]);
    near(actual.mass, expected.mass, scale.mass);
    near(actual.energy, expected.energy, scale.energy);
    near(actual.volume, expected.volume, scale.volume);
}

Stock packet_stock(const EqmomSolverPacket& packet)
{
    Stock stock;
    if (packet.moments.moments.size() == stock.moments.size() && packet.species_moles.size() == stock.moles.size())
    {
        std::ranges::copy(packet.moments.moments, stock.moments.begin());
        std::ranges::copy(packet.species_moles, stock.moles.begin());
    }
    else
        ADD_FAILURE() << "Invalid EQMOM packet channel layout";
    stock.mass = packet.mass_kg;
    stock.energy = packet.internal_energy_J;
    stock.volume = packet.material_volume_m3;
    return stock;
}

void check_packet(const EqmomSolverPacket& packet, const Stock& stock, double carrier_momentum, double drift_momentum)
{
    check_stock(packet_stock(packet), stock, stock);
    near(packet.momentum[2], carrier_momentum + drift_momentum, stock.mass);
    near(packet.drift_momentum[2], drift_momentum, stock.mass);
    for (const auto axis : {0, 1})
    {
        EXPECT_DOUBLE_EQ(packet.momentum[axis], 0.);
        EXPECT_DOUBLE_EQ(packet.drift_momentum[axis], 0.);
    }
}

EqmomSolverBinding make_binding()
{
    const auto catalog = std::make_shared<const SpeciesCatalog>(
        std::vector<SpeciesDefinition>{{47, "G", molar_mass[0], {{"G", 1}}, {SpeciesPhase::Dispersed}},
            {48, "H", molar_mass[1], {{"H", 1}}, {SpeciesPhase::Dispersed}}});
    constexpr char family[] = "Celata planar gas";
    return {std::make_shared<const EqmomPopulationSchema>(catalog, catalog->fingerprint(), family,
                LowMachMixtureSolver::PhaseRoleDescriptor{LowMachMixtureSolver::PhaseRole::DispersedGas, family},
                mass_scale, std::vector<EqmomMassFraction>{{47, mass_fraction[0]}, {48, mass_fraction[1]}},
                std::vector<EqmomSegmentSpec>{{.5 * mass_scale, 2. * mass_scale, EqmomKernelKind::Beta, 1, 3, 1},
                    {2. * mass_scale, 10. * mass_scale, EqmomKernelKind::Beta, 1, 3, 2}},
                EqmomLowerBoundaryPolicy::ClosedPhysicalMinimum, EqmomUpperBoundaryPolicy::FiniteOutletRequired),
        make_ideal_gas_mixture(catalog, {{cv, t0, u0}, {cv, t0, u0}}, {250., 400., 50000., 150000.},
            EnergyConvention::IncludesFormationEnergy, gas_constant),
        {}, {}, {}};
}

std::shared_ptr<EqmomMesh> make_mesh()
{
    const auto ranks = static_cast<std::size_t>(Tpetra::getDefaultComm()->getSize());
    const std::size_t across = ranks % 2 == 0 ? 2 : 1;
    return std::make_shared<EqmomMesh>(std::make_shared<EqmomMesh::Cartesian>(Vec3D<ArrReal>{
                                           ArrReal{0., 1.}, ArrReal{0., 1.}, ArrReal{0., .25, .5, .75, 1.}}),
        EqmomMesh::DistributionOptions{.allow_empty_partitions = true,
            .orthogonal_partitions = std::array{across, std::size_t{1}, ranks / across}});
}

std::size_t layer(double z, double surface)
{
    return static_cast<std::size_t>(z / (depth * surface));
}

double carrier_velocity(std::size_t j)
{
    return .03125 * (j + 1);
}

struct Vessel
{
    std::shared_ptr<EqmomMesh> mesh = make_mesh();
    EqmomPlanarMotion motion{mesh};
    EqmomSolverState state{make_binding()};
    EqmomFaceField carrier{mesh, 0., "Celata prescribed absolute flux"};

    Vessel()
    {
        const auto ranks = mesh->owned_cell_map()->getComm()->getSize();
        if (const auto* expected = std::getenv("SIMPLEFLUID_EQMOM_PLANAR_CELATA_RANKS"))
            EXPECT_EQ(ranks, std::stoi(expected));
        const int empty = sum(static_cast<int>(mesh->num_owned_cells() == 0));
        EXPECT_EQ(empty, ranks / 2);
        EXPECT_EQ(sum(static_cast<int>(mesh->num_owned_cells())), static_cast<int>(layers));
        testing::Test::RecordProperty("mpi_ranks", ranks);
        testing::Test::RecordProperty("empty_owners", empty);

        const auto stock = atoms(count);
        const EqmomExpandedMoments moments{{stock.moments.begin(), stock.moments.end()}};
        for (std::size_t c = 0; c < mesh->num_owned_cells(); ++c)
        {
            const auto j = layer(mesh->cell_centroid(static_cast<LO>(c)).z, 1.);
            EqmomSolverCell cell;
            cell.species_moles.assign(stock.moles.begin(), stock.moles.end());
            cell.number = count[0] + count[1];
            cell.internal_energy_J = stock.energy;
            cell.advected_material_volume_m3 = stock.volume;
            cell.shape = eqmom_pack_moments(*state.binding.schema, cell.number, cell.species_moles, moments);
            cell.velocity = {0., 0., carrier_velocity(j)};
            cell.temperature_seed_K = t0;
            cell.carrier_pressure_pa = p0;
            state.cells.push_back(std::move(cell));
        }
    }

    template<class Value> Value sum(Value local) const
    {
        Value total{};
        Teuchos::reduceAll(*mesh->owned_cell_map()->getComm(), Teuchos::REDUCE_SUM, 1, &local, &total);
        return total;
    }

    Stock sum(const Stock& local) const
    {
        Stock total;
        // Reduce the channels together, including on ranks with no cells or cap faces.
        std::array<double, radii.size() * moment_width + molar_mass.size() + 3> input{}, output{};
        const auto moles = std::ranges::copy(local.moments, input.begin()).out;
        const auto scalars = std::ranges::copy(local.moles, moles).out;
        scalars[0] = local.mass;
        scalars[1] = local.energy;
        scalars[2] = local.volume;
        Teuchos::reduceAll(*mesh->owned_cell_map()->getComm(), Teuchos::REDUCE_SUM, static_cast<int>(input.size()),
            input.data(), output.data());
        std::copy_n(output.begin(), total.moments.size(), total.moments.begin());
        std::copy_n(output.begin() + total.moments.size(), total.moles.size(), total.moles.begin());
        total.mass = output[output.size() - 3];
        total.energy = output[output.size() - 2];
        total.volume = output.back();
        return total;
    }

    void flux(double target, double relative_below_cap = 0.)
    {
        const double old = motion.snapshot().surface_elevation();
        for (const auto face : carrier.owned_face_ids())
        {
            const double z = mesh->face_centroid(face).z / old;
            const double area = mesh->face_area_vector(face).z;
            const double sweep = (target - old) * z * area / dt;
            const bool below_cap = mesh->is_interior_face(face) && z == 1. - depth;
            carrier.set_owned_value(face, sweep + (below_cap ? relative_below_cap * area : 0.));
        }
        carrier.sync_ghosts();
    }

    bool is_cap(LO face) const { return mesh->is_geometry_exterior_face(face) && mesh->face_area_vector(face).z > 0.; }

    EqmomSolverOptions kinetic(double acceleration = -gravity) const
    {
        EqmomSolverOptions options;
        options.scheme = Scheme::KineticEuler;
        options.slip = make_celata2007_eqmom_sample_slip(state.binding, liquid, {{0., 0., acceleration}});
        return options;
    }

    EqmomRestartBinding restart_binding(bool escape) const
    {
        return {Scheme::KineticEuler, false, dt, "two-species ideal Celata gas",
            escape ? "Celata2007 report-only kinetic with absorbing zmax" : "Celata2007 report-only kinetic closed",
            "unit Cartesian column, homothetic axial motion"};
    }

    EqmomPlanarEscapeResult advance(double target, double pressure, EqmomSolverOptions options, bool escape)
    {
        const std::vector pressures(state.cells.size(), pressure);
        options.planar_carrier_pressures_pa = pressures;
        if (escape)
            return advance_eqmom_planar_ale_with_escape(carrier, state, motion, target, dt, cap, options);
        return {advance_eqmom_planar_ale(carrier, state, motion, target, dt, options), {}};
    }
};

Stock totals(const EqmomStateReport& report)
{
    Stock stock;
    for (std::size_t r = 0; r < radii.size(); ++r)
        std::ranges::copy(report.segments.at(r).moments, stock.moments.begin() + r * moment_width);
    std::ranges::copy(report.species_moles, stock.moles.begin());
    stock.mass = report.mass_kg;
    stock.energy = report.internal_energy_J;
    stock.volume = report.eos_volume_m3;
    return stock;
}

Stock check_balance(
    const Vessel& vessel, const Stock& before, const EqmomPlanarEscapeResult& result, double pressure, bool escape)
{
    const auto& advance = result.advance;
    EXPECT_FALSE(vessel.motion.has_active_trial());
    EXPECT_EQ(advance.state.step, vessel.state.step + 1);
    EXPECT_EQ(advance.state.time_s, vessel.state.time_s + dt);
    EXPECT_EQ(advance.owned_faces.size(), vessel.mesh->num_owned_faces());
    EXPECT_EQ(advance.mechanical_work_J.size(), advance.state.cells.size());

    Stock local_escape;
    std::vector<std::size_t> expected_rows;
    for (const auto face : vessel.carrier.owned_face_ids())
    {
        if (!vessel.mesh->is_geometry_exterior_face(face))
            continue;
        const auto row = vessel.carrier.owned_row(face);
        const auto& receipt = advance.owned_faces.at(row);
        check_packet(receipt.backward, {}, 0., 0.);
        if (escape && vessel.is_cap(face))
        {
            expected_rows.push_back(row);
            local_escape += packet_stock(receipt.forward);
        }
        else
            check_packet(receipt.forward, {}, 0., 0.);
    }
    EXPECT_EQ(result.top_face_rows, expected_rows);
    EXPECT_EQ(vessel.sum(static_cast<int>(expected_rows.size())), int(escape));
    const auto escaped = vessel.sum(local_escape);

    const auto report = report_eqmom_state(*vessel.mesh, advance.state);
    auto after = totals(report);
    const double work =
        vessel.sum(std::accumulate(advance.mechanical_work_J.begin(), advance.mechanical_work_J.end(), 0.));
    near(work, -pressure * (after.volume - report.advected_material_volume_m3), p0 * before.volume);
    for (std::size_t c = 0; c < advance.state.cells.size(); ++c)
    {
        const auto& cell = advance.state.cells[c];
        const double moles = std::accumulate(cell.species_moles.begin(), cell.species_moles.end(), 0.);
        const double temperature = t0 + (cell.internal_energy_J / moles - u0) / cv;
        const double volume = moles * gas_constant * temperature / pressure;
        EXPECT_DOUBLE_EQ(cell.carrier_pressure_pa, pressure);
        near(cell.temperature_seed_K, temperature, t0);
        near(report.owned_cells.at(c).eos_volume_m3, volume, volume);
        near(advance.mechanical_work_J.at(c), -pressure * (volume - cell.advected_material_volume_m3), p0 * volume);
    }
    after.volume = report.advected_material_volume_m3;
    after.energy -= work;
    after += escaped;
    check_stock(after, before, before);
    return escaped;
}

void check_first_kinetic_packets(
    const Vessel& vessel, const EqmomPlanarEscapeResult& result, bool escape, double relative_below_cap = 0.)
{
    const std::array speed{terminal_speed(radii[0]), terminal_speed(radii[1])};
    const double surface = vessel.motion.snapshot().surface_elevation();
    for (const auto face : vessel.carrier.owned_face_ids())
    {
        SCOPED_TRACE(face);
        const bool exterior = vessel.mesh->is_geometry_exterior_face(face);
        const double area = vessel.mesh->face_area_vector(face).z;
        const double elevation = vessel.mesh->face_centroid(face).z;
        const double relative = std::abs(elevation - surface * (1. - depth)) < 1e-12 ? relative_below_cap : 0.;
        const auto owner = vessel.mesh->owner_cell(face);
        const auto& packets = result.advance.owned_faces.at(vessel.carrier.owned_row(face));
        for (const bool forward : {true, false})
        {
            const auto& packet = forward ? packets.forward : packets.backward;
            if (exterior && !(escape && forward && vessel.is_cap(face)))
            {
                check_packet(packet, {}, 0., 0.);
                continue;
            }
            const auto donor = forward ? owner : vessel.mesh->opposite_or_periodic_neighbor_cell(face, owner);
            const auto j = layer(vessel.mesh->cell_centroid(donor).z, surface);
            std::array<double, radii.size()> moved{};
            double drift_momentum = 0.;
            for (std::size_t r = 0; r < radii.size(); ++r)
            {
                const double rate = area * (exterior ? speed[r] : relative + speed[r]);
                moved[r] = count[r] * dt * std::max(0., forward ? rate : -rate) / depth;
                drift_momentum += moved[r] * rho_g * sphere_volume(radii[r]) * speed[r];
            }
            const auto stock = atoms(moved);
            check_packet(packet, stock, stock.mass * carrier_velocity(j), drift_momentum);
        }
    }
}

TEST(LowMachEqmomPlanarCelata2007, KineticClosedMovingConservesAndSorts)
{
    for (const double surface : {first_surface, 2. - first_surface})
    {
        SCOPED_TRACE(surface);
        Vessel vessel;
        const auto before = totals(report_eqmom_state(*vessel.mesh, vessel.state));
        const double pressure = surface > 1. ? .98 * p0 : 1.02 * p0;
        const auto epoch = vessel.mesh->geometry_epoch();
        vessel.flux(surface);
        const auto result = vessel.advance(surface, pressure, vessel.kinetic(), false);
        const auto& advance = result.advance;
        EXPECT_EQ(advance.euler_stages, 1u);
        EXPECT_EQ(advance.substep_durations_s, (std::vector{dt}));
        EXPECT_NE(vessel.mesh->geometry_epoch(), epoch);
        EXPECT_DOUBLE_EQ(vessel.motion.snapshot().surface_elevation(), surface);
        near(advance.maximum_cfl, dt * terminal_speed(radii[1]) / depth, 1.);
        check_first_kinetic_packets(vessel, result, false);
        check_balance(vessel, before, result, pressure, false);
        const auto report = report_eqmom_state(*vessel.mesh, advance.state);
        for (std::size_t c = 0; c < advance.state.cells.size(); ++c)
        {
            const auto cell = static_cast<LO>(c);
            near(vessel.mesh->cell_volume(cell), depth * surface, depth);
            EXPECT_LT(advance.mechanical_work_J.at(c) * (surface - 1.), 0.);
            if (layer(vessel.mesh->cell_centroid(cell).z, surface) == layers - 1)
            {
                const auto& segments = report.owned_cells.at(c).segments;
                const double small = segments.at(0).moments.at(0) / count[0];
                const double large = segments.at(1).moments.at(0) / count[1];
                EXPECT_GT(large, small);
                EXPECT_GT(small, 1.);
            }
        }

        if (surface < 1.)
            continue;

        // Fail the endpoint pressure-work recovery after the closed transport has run.
        vessel.state = advance.state;
        const auto archived =
            serialize_eqmom_restart(*vessel.mesh, vessel.state, vessel.restart_binding(false), &vessel.motion);
        const auto accepted_epoch = vessel.mesh->geometry_epoch();
        const auto interval = [&]
        {
            const auto old = vessel.motion.old_cell_volumes(), now = vessel.motion.new_cell_volumes();
            const auto sweeps = vessel.motion.face_mesh_fluxes();
            return std::array{std::vector(old.begin(), old.end()), std::vector(now.begin(), now.end()),
                std::vector(sweeps.begin(), sweeps.end())};
        };
        const auto accepted_interval = interval();
        auto invalid = vessel.kinetic();
        const auto sample_slip = invalid.slip;
        int evaluations = 0;
        invalid.slip = [&](const EqmomSlipSample& sample, const EqmomSolverCell& donor)
        {
            ++evaluations;
            return sample_slip(sample, donor);
        };
        std::vector endpoint(vessel.state.cells.size(), p0);
        for (std::size_t c = 0; c < endpoint.size(); ++c)
            if (layer(vessel.mesh->cell_centroid(static_cast<LO>(c)).z, surface) == layers - 1)
                endpoint[c] = 160000.;
        invalid.planar_carrier_pressures_pa = endpoint;
        vessel.flux(1.);
        EXPECT_THROW((void) advance_eqmom_planar_ale(vessel.carrier, vessel.state, vessel.motion, 1., dt, invalid),
            std::exception);
        EXPECT_GT(vessel.sum(evaluations), 0);
        EXPECT_FALSE(vessel.motion.has_active_trial());
        EXPECT_DOUBLE_EQ(vessel.motion.snapshot().surface_elevation(), surface);
        EXPECT_EQ(vessel.mesh->geometry_epoch(), accepted_epoch);
        EXPECT_EQ(interval(), accepted_interval);
        EXPECT_EQ(serialize_eqmom_restart(*vessel.mesh, vessel.state, vessel.restart_binding(false), &vessel.motion),
            archived);
    }
}

TEST(LowMachEqmomPlanarCelata2007, KineticEscapeBalancesAndContinues)
{
    Vessel live;
    const auto initial = totals(report_eqmom_state(*live.mesh, live.state));
    const auto options = live.kinetic();
    live.flux(first_surface);
    auto first = live.advance(first_surface, .98 * p0, options, true);
    EXPECT_EQ(first.advance.euler_stages, 1u);
    check_first_kinetic_packets(live, first, true);
    const auto receiver = check_balance(live, initial, first, .98 * p0, true);
    EXPECT_GT(receiver.moments[moment_width] / count[1], receiver.moments[0] / count[0]);
    EXPECT_GT(receiver.moments[0], 0.);
    EXPECT_LT(receiver.energy, 0.);
    EXPECT_EQ(live.state.step, 0u);
    live.state = std::move(first.advance.state);

    const auto binding = live.restart_binding(true);
    const auto bytes = serialize_eqmom_restart(*live.mesh, live.state, binding, &live.motion);
    EXPECT_GE(bytes.size(), 24u);
    if (bytes.size() >= 24)
    {
        EXPECT_EQ(bytes[8], std::byte{12});
        EXPECT_EQ(bytes[16], std::byte{7});
    }
    Vessel resumed;
    EXPECT_THROW(
        restore_eqmom_restart(*resumed.mesh, bytes, resumed.state, resumed.restart_binding(false), &resumed.motion),
        std::exception);
    EXPECT_DOUBLE_EQ(resumed.motion.snapshot().surface_elevation(), 1.);
    EXPECT_EQ(resumed.state.step, 0u);
    restore_eqmom_restart(*resumed.mesh, bytes, resumed.state, binding, &resumed.motion);
    EXPECT_DOUBLE_EQ(resumed.motion.snapshot().surface_elevation(), first_surface);
    EXPECT_EQ(serialize_eqmom_restart(*resumed.mesh, resumed.state, binding, &resumed.motion), bytes);

    auto live_receiver = receiver, resumed_receiver = receiver;
    double interval_work =
        live.sum(std::accumulate(first.advance.mechanical_work_J.begin(), first.advance.mechanical_work_J.end(), 0.));
    for (const double surface : {1.03125, 1.09375})
    {
        SCOPED_TRACE(surface);
        const auto before = totals(report_eqmom_state(*live.mesh, live.state));
        live.flux(surface);
        resumed.flux(surface);
        const double pressure = surface < live.motion.snapshot().surface_elevation() ? 1.01 * p0 : .99 * p0;
        auto a = live.advance(surface, pressure, options, true);
        auto b = resumed.advance(surface, pressure, resumed.kinetic(), true);
        const auto live_escape = check_balance(live, before, a, pressure, true);
        const auto resumed_escape = check_balance(resumed, before, b, pressure, true);
        live_receiver += live_escape;
        resumed_receiver += resumed_escape;
        EXPECT_GT(live_escape.mass, 0.);
        EXPECT_EQ(a.top_face_rows, b.top_face_rows);
        for (std::size_t f = 0; f < a.advance.owned_faces.size(); ++f)
        {
            const auto& x = a.advance.owned_faces.at(f);
            const auto& y = b.advance.owned_faces.at(f);
            for (const auto& [left, right] : {std::pair{&x.forward, &y.forward}, std::pair{&x.backward, &y.backward}})
            {
                const auto stock = packet_stock(*left);
                check_packet(*right, stock, left->momentum[2] - left->drift_momentum[2], left->drift_momentum[2]);
            }
        }
        interval_work +=
            live.sum(std::accumulate(a.advance.mechanical_work_J.begin(), a.advance.mechanical_work_J.end(), 0.));
        live.state = std::move(a.advance.state);
        resumed.state = std::move(b.advance.state);
        EXPECT_EQ(serialize_eqmom_restart(*live.mesh, live.state, binding, &live.motion),
            serialize_eqmom_restart(*resumed.mesh, resumed.state, binding, &resumed.motion));
    }

    check_stock(resumed_receiver, live_receiver, receiver);
    const auto report = report_eqmom_state(*live.mesh, live.state);
    auto remaining = totals(report);
    remaining.energy -= interval_work;
    remaining += live_receiver;
    // Pressure work changes EOS volume between intervals. Each interval checks its own transported-volume budget.
    remaining.volume = initial.volume;
    check_stock(remaining, initial, initial);
}

TEST(LowMachEqmomPlanarCelata2007, KineticEscapeClosesUnderZeroOrReversedGravity)
{
    for (const auto acceleration : {0., gravity})
    {
        SCOPED_TRACE(acceleration);
        Vessel vessel;
        const auto before = totals(report_eqmom_state(*vessel.mesh, vessel.state));
        vessel.flux(first_surface);
        const auto result = vessel.advance(first_surface, p0, vessel.kinetic(acceleration), true);
        const auto escaped = check_balance(vessel, before, result, p0, true);
        check_stock(escaped, {}, {});
        double downward = 0., upward = 0.;
        for (const auto face : vessel.carrier.owned_face_ids())
        {
            const auto& packets = result.advance.owned_faces.at(vessel.carrier.owned_row(face));
            const auto area = vessel.mesh->face_area_vector(face).z;
            downward += area > 0. ? packets.backward.mass_kg : packets.forward.mass_kg;
            upward += area > 0. ? packets.forward.mass_kg : packets.backward.mass_kg;
        }
        near(vessel.sum(upward), 0., before.mass);
        if (acceleration > 0.)
            EXPECT_GT(vessel.sum(downward), 0.);
        else
            near(vessel.sum(downward), 0., before.mass);
    }
}

TEST(LowMachEqmomPlanarCelata2007, KineticEscapeSharesCflAndRollsBack)
{
    constexpr double counterflow = -.35, cfl = .15;
    Vessel vessel;
    vessel.flux(first_surface, counterflow);
    const auto before = totals(report_eqmom_state(*vessel.mesh, vessel.state));
    const auto binding = vessel.restart_binding(true);
    const auto saved = serialize_eqmom_restart(*vessel.mesh, vessel.state, binding, &vessel.motion);
    const auto epoch = vessel.mesh->geometry_epoch();
    const auto check_rollback = [&]
    {
        EXPECT_FALSE(vessel.motion.has_active_trial());
        EXPECT_DOUBLE_EQ(vessel.motion.snapshot().surface_elevation(), 1.);
        EXPECT_EQ(vessel.mesh->geometry_epoch(), epoch);
        EXPECT_EQ(serialize_eqmom_restart(*vessel.mesh, vessel.state, binding, &vessel.motion), saved);
    };
    auto options = vessel.kinetic();
    options.kinetic_cfl = cfl;
    options.max_substeps = 1;
    // The cap fraction and the counterflow fraction individually fit. Both debit the top donor.
    EXPECT_LT(dt * terminal_speed(radii[1]) / depth, cfl);
    EXPECT_LT(dt * (-counterflow - terminal_speed(radii[0])) / depth, cfl);
    EXPECT_GT(dt * -counterflow / depth, cfl);
    EXPECT_THROW((void) vessel.advance(first_surface, p0, options, true), std::exception);
    check_rollback();

    options.kinetic_cfl = .9;
    // Only the cap sees this too-small outward bound. Its donor is owned by exactly one rank.
    const auto upper_donor = [&]
    {
        std::vector<bool> upper(vessel.state.cells.size());
        for (std::size_t c = 0; c < upper.size(); ++c)
            upper[c] = layer(vessel.mesh->cell_centroid(static_cast<LO>(c)).z, 1.) == layers - 1;
        return upper;
    }();
    int cap_calls = 0;
    options.continuous_normal_speed_bound = [&](std::size_t c, const EqmomVector& outward)
    {
        if (upper_donor.at(c) && outward.z > 0.)
        {
            ++cap_calls;
            return .24;
        }
        return outward.z == 0. ? 0. : .3;
    };
    EXPECT_THROW((void) vessel.advance(first_surface, p0, options, true), std::exception);
    EXPECT_GT(vessel.sum(cap_calls), 0);
    check_rollback();

    options.continuous_normal_speed_bound = {};
    int local_rejections = 0;
    const auto sample_slip = options.slip;
    options.slip = [&](const EqmomSlipSample& sample, const EqmomSolverCell& donor)
    {
        if (donor.velocity.z == carrier_velocity(layers - 1))
        {
            ++local_rejections;
            throw std::runtime_error("single-owner Celata evaluation failure");
        }
        return sample_slip(sample, donor);
    };
    EXPECT_THROW((void) vessel.advance(first_surface, p0, options, true), std::exception);
    EXPECT_EQ(vessel.sum(local_rejections), 1);
    check_rollback();

    options.slip = sample_slip;
    options.continuous_normal_speed_bound = [&](std::size_t c, const EqmomVector& outward)
    {
        if (outward.z > 0.)
            return .26;
        if (upper_donor.at(c) && outward.z < 0.)
            return .19;
        return 0.;
    };
    const auto result = vessel.advance(first_surface, p0, options, true);
    EXPECT_EQ(result.advance.substep_durations_s, (std::vector{dt}));
    near(result.advance.maximum_cfl, dt * (.26 + .19) / depth, 1.);
    check_first_kinetic_packets(vessel, result, true, counterflow);
    check_balance(vessel, before, result, p0, true);

    Vessel subcycling;
    subcycling.flux(first_surface, counterflow);
    options = subcycling.kinetic();
    options.kinetic_cfl = cfl;
    const auto subdivided = subcycling.advance(first_surface, p0, options, true);
    EXPECT_GT(subdivided.advance.substep_durations_s.size(), 1u);
    EXPECT_LE(subdivided.advance.maximum_cfl, cfl);
    near(std::accumulate(
             subdivided.advance.substep_durations_s.begin(), subdivided.advance.substep_durations_s.end(), 0.),
        dt, dt);
    check_balance(subcycling, before, subdivided, p0, true);
}

TEST(LowMachEqmomPlanarCelata2007, SuppliedFamilyTvdMcClosedAndEscape)
{
    for (const auto scheme : {Scheme::RealizableLinearSSPRK2, Scheme::TvdMc})
        for (const bool escape : {false, true})
        {
            SCOPED_TRACE(static_cast<int>(scheme));
            SCOPED_TRACE(escape);
            const auto mode = scheme == Scheme::TvdMc ? RadiusMode::SauterMean : RadiusMode::VolumeMean;
            Vessel vessel;
            const auto before = totals(report_eqmom_state(*vessel.mesh, vessel.state));
            const auto stock = atoms(count);
            const double area =
                4. * std::numbers::pi * (count[0] * radii[0] * radii[0] + count[1] * radii[1] * radii[1]);
            const double mean = mode == RadiusMode::VolumeMean
                                    ? std::cbrt(stock.volume / (sphere_volume(1.) * (count[0] + count[1])))
                                    : 3. * stock.volume / area;
            const double speed = terminal_speed(mean);
            const auto raw = populate_celata2007_eqmom_family_drift(*vessel.mesh, vessel.state, liquid,
                {{0., 0., -gravity}}, mode, Celata2007WallPolicy::ZeroNormalAtImpermeableWalls, escape ? cap : "");
            EXPECT_EQ(raw.size(), vessel.state.cells.size());
            for (std::size_t c = 0; c < vessel.state.cells.size(); ++c)
            {
                const auto j = layer(vessel.mesh->cell_centroid(static_cast<LO>(c)).z, 1.);
                const double effective = j == 0 || (!escape && j == layers - 1) ? 0. : speed;
                near(raw.at(c).radius, mean, mean);
                near(raw.at(c).velocity.z, speed, speed);
                near(vessel.state.cells[c].drift_velocity.value_or(EqmomVector{}).z, effective, speed);
            }

            // Cancel the projected slip at the sole interior face of the top cell in the escape case.
            vessel.flux(first_surface, escape ? -speed : 0.);
            const auto result =
                vessel.advance(first_surface, .98 * p0, {.scheme = scheme, .use_supplied_drift = true}, escape);
            EXPECT_EQ(result.advance.euler_stages, 2u);
            EXPECT_EQ(result.advance.substep_durations_s, (std::vector{dt}));
            const auto escaped = check_balance(vessel, before, result, .98 * p0, escape);
            double interior_mass = 0.;
            for (const auto face : vessel.carrier.owned_face_ids())
                if (vessel.mesh->is_interior_face(face))
                {
                    const auto& receipt = result.advance.owned_faces.at(vessel.carrier.owned_row(face));
                    interior_mass += receipt.forward.mass_kg + receipt.backward.mass_kg;
                }
            EXPECT_GT(vessel.sum(interior_mass), 0.);
            if (escape)
            {
                // First stage debits the old center stock. The second uses its retained amount at the new volume.
                const double first = dt * speed / depth;
                const double fraction = .5 * (first + (1. - first) * first / first_surface);
                check_stock(escaped, atoms({count[0] * fraction, count[1] * fraction}), stock);
            }
        }
}
} // namespace
} // namespace SimpleFluid::Reacting
