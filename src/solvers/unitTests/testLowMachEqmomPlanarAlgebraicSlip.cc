/** Closed prescribed planar EQMOM qualification for algebraic kinetic slip. */
#include "solvers/LowMachQbmmAlgebraicSlip.hh"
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
using Drag = AlgebraicBubbleSlipModel;
using Counts = std::array<double, 2>;

const auto environment = testing::AddGlobalTestEnvironment(new utils_test::KokkosEnvironment);
constexpr double p0 = 101325., t0 = 330., gas_constant = 8.31446261815324, cv = 20., reference_energy = -200.;
constexpr double rho_l = 998., gravity = 9.81, dt = .25, depth = .5, exponent = 3.25;
constexpr double expansion = 1.125, compression = .875;
constexpr std::array radii{.00055, .0008}, initial_pressures{p0, .875 * p0}, initial_fractions{.18, .11};
constexpr std::array molar_mass{.028, .032}, mass_fraction{.7, .3}, velocity{.0625, .03125};
constexpr double moles_per_kg = mass_fraction[0] / molar_mass[0] + mass_fraction[1] / molar_mass[1];

constexpr double sphere_volume(double radius)
{
    return 4. * std::numbers::pi * radius * radius * radius / 3.;
}

constexpr double rho_g = p0 / (moles_per_kg * gas_constant * t0);
constexpr std::array masses{rho_g * sphere_volume(radii[0]), rho_g * sphere_volume(radii[1])};
constexpr std::array coordinates{.5, (masses[1] / masses[0] - 1.5) / 3.};
constexpr std::size_t moment_width = 3;

double atom_volume(std::size_t segment, double pressure)
{
    return masses[segment] * moles_per_kg * gas_constant * t0 / pressure;
}

Counts initial_counts(std::size_t layer)
{
    return {.45 * depth * initial_fractions[layer] / atom_volume(0, initial_pressures[layer]),
        .55 * depth * initial_fractions[layer] / atom_volume(1, initial_pressures[layer])};
}

void near(double actual, double expected, double scale, double tolerance = 3e-11)
{
    EXPECT_NEAR(actual, expected, tolerance * std::abs(scale));
}

AlgebraicLiquidProperties liquid(Drag model)
{
    constexpr double viscosity = .002, tension = .14;
    if (model == Drag::Stokes)
        return {rho_l, .05, {}};
    if (model == Drag::SchillerNaumann)
        return {rho_l, viscosity, {}};
    return {rho_l, viscosity, tension};
}

double terminal_speed(Drag model, double radius, double gas_density)
{
    const auto properties = liquid(model);
    const double force = 8. * radius * gravity * (1. - gas_density / rho_l) / 3.;
    const double reynolds_per_speed = 2. * rho_l * radius / properties.mu_l;
    if (model == Drag::Stokes)
        return force * reynolds_per_speed / 24.;

    // Solve the drag balance directly in speed space using an independent bracket for this fixture.
    double lower = 0., upper = 2.;
    for (int i = 0; i < 56; ++i)
    {
        const double speed = std::midpoint(lower, upper);
        const double reynolds = reynolds_per_speed * speed;
        const double spherical = 24. * (1. + .15 * std::pow(reynolds, .687));
        double drag = std::max(spherical / reynolds, .44);
        if (properties.sigma)
        {
            const double eo = 4. * gravity * radius * radius * (rho_l - gas_density) / *properties.sigma;
            double numerator = spherical;
            if (model == Drag::Tomiyama1998Pure)
                numerator = std::min(2. * spherical / 3., 48.);
            if (model == Drag::Tomiyama1998SlightlyContaminated)
                numerator = std::min(spherical, 72.);
            drag = std::max(numerator / reynolds, 8. * eo / (3. * (eo + 4.)));
        }
        if (drag * speed * speed < force)
            lower = speed;
        else
            upper = speed;
    }
    return std::midpoint(lower, upper);
}

EqmomSolverBinding make_binding()
{
    const auto catalog = std::make_shared<const SpeciesCatalog>(
        std::vector<SpeciesDefinition>{{47, "G", molar_mass[0], {{"G", 1}}, {SpeciesPhase::Dispersed}},
            {48, "H", molar_mass[1], {{"H", 1}}, {SpeciesPhase::Dispersed}}});
    constexpr char name[] = "algebraic slip gas";
    return {std::make_shared<const EqmomPopulationSchema>(catalog, catalog->fingerprint(), name,
                LowMachMixtureSolver::PhaseRoleDescriptor{LowMachMixtureSolver::PhaseRole::DispersedGas, name},
                masses[0], std::vector<EqmomMassFraction>{{47, mass_fraction[0]}, {48, mass_fraction[1]}},
                std::vector<EqmomSegmentSpec>{{.5 * masses[0], 1.5 * masses[0], EqmomKernelKind::Beta, 1, 3, 1},
                    {1.5 * masses[0], 4.5 * masses[0], EqmomKernelKind::Beta, 1, 3, 2}},
                EqmomLowerBoundaryPolicy::ClosedPhysicalMinimum, EqmomUpperBoundaryPolicy::FiniteOutletRequired),
        make_ideal_gas_mixture(catalog, {{cv, t0, reference_energy}, {cv, t0, reference_energy}},
            {250., 400., 50000., 150000.}, EnergyConvention::IncludesFormationEnergy, gas_constant),
        {}, {}, {}};
}

std::shared_ptr<EqmomMesh> make_mesh()
{
    const auto ranks = static_cast<std::size_t>(Tpetra::getDefaultComm()->getSize());
    const std::size_t across = ranks % 2 == 0 ? 2 : 1;
    return std::make_shared<EqmomMesh>(std::make_shared<EqmomMesh::Cartesian>(
                                           Vec3D<ArrReal>{ArrReal{0., 1.}, ArrReal{0., 1.}, ArrReal{0., depth, 1.}}),
        EqmomMesh::DistributionOptions{.allow_empty_partitions = true,
            .orthogonal_partitions = std::array{across, std::size_t{1}, ranks / across}});
}

struct Column
{
    std::shared_ptr<EqmomMesh> mesh = make_mesh();
    EqmomPlanarMotion motion{mesh};
    EqmomSolverState state{make_binding()};
    EqmomFaceField carrier{mesh, 0., "Algebraic EQMOM absolute carrier flux"};
    std::vector<std::size_t> owned_layers;

    Column()
    {
        const auto ranks = Tpetra::getDefaultComm()->getSize();
        if (const auto* expected = std::getenv("SIMPLEFLUID_EQMOM_PLANAR_ALGEBRAIC_RANKS"))
            EXPECT_EQ(ranks, std::stoi(expected));
        const int empty = sum(static_cast<int>(mesh->num_owned_cells() == 0));
        EXPECT_EQ(empty, ranks / 2);
        EXPECT_EQ(sum(static_cast<int>(mesh->num_owned_cells())), 2);
        testing::Test::RecordProperty("mpi_ranks", ranks);
        testing::Test::RecordProperty("empty_owners", empty);
        for (std::size_t c = 0; c < mesh->num_owned_cells(); ++c)
        {
            const std::size_t j = mesh->cell_centroid(static_cast<LO>(c)).z > depth;
            owned_layers.push_back(j);
            const auto count = initial_counts(j);
            const double mass = std::inner_product(count.begin(), count.end(), masses.begin(), 0.);
            auto& cell = state.cells.emplace_back();
            cell.number = count[0] + count[1];
            for (std::size_t s = 0; s < molar_mass.size(); ++s)
                cell.species_moles.push_back(mass * mass_fraction[s] / molar_mass[s]);
            cell.internal_energy_J = mass * moles_per_kg * reference_energy;
            cell.carrier_pressure_pa = initial_pressures[j];
            cell.temperature_seed_K = t0;
            // Deliberately distinct from the accepted EOS volume.
            cell.advected_material_volume_m3 = .75 * depth * initial_fractions[j];
            cell.velocity.z = velocity[j];

            EqmomExpandedMoments moments{std::vector<double>(moment_width * count.size())};
            for (std::size_t r = 0; r < count.size(); ++r)
            {
                double moment = count[r];
                for (double& entry : moments.segment(*state.binding.schema, r))
                {
                    entry = moment;
                    moment *= coordinates[r];
                }
            }
            cell.shape = eqmom_pack_moments(*state.binding.schema, cell.number, cell.species_moles, moments);
        }
    }

    template<class Value> Value sum(Value local) const
    {
        Value global{};
        Teuchos::reduceAll(*mesh->owned_cell_map()->getComm(), Teuchos::REDUCE_SUM, 1, &local, &global);
        return global;
    }

    std::size_t layer(std::size_t cell) const { return owned_layers.at(cell); }

    EqmomSolverOptions kinetic(Drag model, double cfl = .9, RichardsonZakiOptions rz = {}) const
    {
        return {.scheme = EqmomTransportScheme::KineticEuler,
            .kinetic_cfl = cfl,
            .slip = make_algebraic_eqmom_sample_slip(state.binding, {liquid(model)},
                {.model = model,
                    .gravity_m_per_s2 = {0., 0., -gravity},
                    .richardson_zaki = rz,
                    .relative_tolerance = 1e-12})};
    }

    void flux(double target)
    {
        const double surface = motion.snapshot().surface_elevation();
        for (const auto face : carrier.owned_face_ids())
        {
            const double height = mesh->face_centroid(face).z;
            const double area = mesh->face_area_vector(face).z;
            carrier.set_owned_value(face, (target - surface) * (height / surface) * area / dt);
        }
        carrier.sync_ghosts();
    }

    EqmomAdvancementResult advance(double target, std::span<const double> pressure, EqmomSolverOptions options)
    {
        flux(target);
        options.planar_carrier_pressures_pa = pressure;
        return advance_eqmom_planar_ale(carrier, state, motion, target, dt, options);
    }

    std::vector<double> pressure(double factor) const
    {
        std::vector<double> values;
        for (const auto& cell : state.cells)
            values.push_back(factor * cell.carrier_pressure_pa);
        return values;
    }
};

void check_zero_packet(const EqmomSolverPacket& packet)
{
    for (const auto& channel : {std::span{packet.moments.moments}, std::span{packet.species_moles},
             std::span<const double>{packet.momentum}, std::span<const double>{packet.drift_momentum}})
        for (const double value : channel)
            EXPECT_EQ(value, 0.);
    EXPECT_EQ(packet.internal_energy_J, 0.);
    EXPECT_EQ(packet.material_volume_m3, 0.);
    EXPECT_EQ(packet.mass_kg, 0.);
}

const EqmomSolverPacket* check_closed_faces(const Column& column, const EqmomAdvancementResult& result)
{
    EXPECT_EQ(result.owned_faces.size(), column.mesh->num_owned_faces());
    const EqmomSolverPacket* upward = nullptr;
    for (const auto face : column.carrier.owned_face_ids())
    {
        const auto& receipt = result.owned_faces.at(column.carrier.owned_row(face));
        if (column.mesh->is_geometry_exterior_face(face))
        {
            check_zero_packet(receipt.forward);
            check_zero_packet(receipt.backward);
        }
        else if (column.mesh->face_area_vector(face).z > 0.)
        {
            upward = &receipt.forward;
            check_zero_packet(receipt.backward);
        }
        else
        {
            upward = &receipt.backward;
            check_zero_packet(receipt.forward);
        }
    }
    EXPECT_EQ(column.sum(static_cast<int>(upward != nullptr)), 1);
    return upward;
}

EqmomStateReport check_balance(const Column& column, const EqmomStateReport& before,
    const EqmomAdvancementResult& result, std::span<const double> pressure, const EqmomSolverPacket* upward)
{
    const auto after = report_eqmom_state(*column.mesh, result.state);
    const double transported_energy = column.sum(upward ? upward->internal_energy_J : 0.);
    const double transported_volume = column.sum(upward ? upward->material_volume_m3 : 0.);
    const double work =
        column.sum(std::accumulate(result.mechanical_work_J.begin(), result.mechanical_work_J.end(), 0.));
    EXPECT_FALSE(column.motion.has_active_trial());
    EXPECT_EQ(result.state.step, column.state.step + 1);
    near(result.state.time_s, column.state.time_s + dt, dt);
    near(after.number, before.number, before.number);
    near(after.mass_kg, before.mass_kg, before.mass_kg);
    EXPECT_LT(before.internal_energy_J, 0.);
    near(after.internal_energy_J, before.internal_energy_J + work, before.internal_energy_J);
    near(after.advected_material_volume_m3, before.eos_volume_m3, before.eos_volume_m3);
    for (std::size_t s = 0; s < molar_mass.size(); ++s)
        near(after.species_moles.at(s), before.species_moles.at(s), before.species_moles.at(s));
    for (std::size_t r = 0; r < radii.size(); ++r)
        for (std::size_t k = 0; k < moment_width; ++k)
            near(after.segments.at(r).moments.at(k), before.segments.at(r).moments.at(k),
                before.segments.at(r).moments.at(k));
    EXPECT_EQ(result.mechanical_work_J.size(), result.state.cells.size());
    for (std::size_t c = 0; c < result.state.cells.size(); ++c)
    {
        const auto& cell = result.state.cells[c];
        const double sign = column.layer(c) == 0 ? -1. : 1.;
        const double transported = column.state.cells[c].internal_energy_J + sign * transported_energy;
        const double volume = before.owned_cells.at(c).eos_volume_m3 + sign * transported_volume;
        const double moles = std::accumulate(cell.species_moles.begin(), cell.species_moles.end(), 0.);
        // Solve U(T) - U_transport = -p_end (nRT/p_end - V_transport).
        const double temperature =
            (transported + pressure[c] * volume + moles * (cv * t0 - reference_energy)) / (moles * (cv + gas_constant));
        const double eos_volume = moles * gas_constant * temperature / pressure[c];
        near(cell.carrier_pressure_pa, pressure[c], p0);
        near(cell.temperature_seed_K, temperature, t0);
        near(after.owned_cells.at(c).eos_volume_m3, eos_volume, volume);
        near(cell.advected_material_volume_m3, volume, volume);
        near(result.mechanical_work_J.at(c), -pressure[c] * (eos_volume - volume), p0 * volume);
        near(cell.internal_energy_J, transported + result.mechanical_work_J.at(c), transported);
    }
    return after;
}

struct Observation
{
    double alpha, work_volume, weight, speed;
};

Counts check_transport(double target, Drag model, double cfl = .9, RichardsonZakiOptions rz = {})
{
    Column column;
    const auto before = report_eqmom_state(*column.mesh, column.state);
    auto options = column.kinetic(model, cfl, rz);
    const auto law = options.slip;
    std::array<std::array<std::vector<Observation>, 2>, 2> observations;
    options.slip = [&](const EqmomSlipSample& sample, const EqmomSolverCell& donor)
    {
        const std::size_t j = donor.velocity.z < std::midpoint(velocity[0], velocity[1]);
        const auto speed = law(sample, donor);
        observations[j]
            .at(sample.point.segment_index)
            .push_back({sample.gas_volume_fraction, donor.advected_material_volume_m3, sample.point.weight, speed.z});
        return speed;
    };
    const auto pressure = column.pressure(target > 1. ? .95 : 1.05);
    const auto epoch = column.mesh->geometry_epoch();
    const auto result = column.advance(target, pressure, options);
    EXPECT_NE(column.mesh->geometry_epoch(), epoch);
    near(column.motion.snapshot().surface_elevation(), target, 1.);
    EXPECT_EQ(result.euler_stages, result.substep_durations_s.size());
    if (rz.enabled)
        EXPECT_GT(result.euler_stages, 1u);
    else
        EXPECT_EQ(result.euler_stages, 1u);

    const auto upward = check_closed_faces(column, result);
    const auto after = check_balance(column, before, result, pressure, upward);
    auto remaining = std::array{initial_counts(0), initial_counts(1)};
    std::array work_volume{depth * initial_fractions[0], depth * initial_fractions[1]};
    Counts transferred{};
    double elapsed = 0., drift_momentum = 0., expected_max_cfl = 0.;
    int eos_work_differences = 0;
    for (std::size_t stage = 0; stage < result.substep_durations_s.size(); ++stage)
    {
        SCOPED_TRACE(stage);
        const double h = result.substep_durations_s[stage];
        const double bulk = depth * (1. + (target - 1.) * elapsed / dt);
        std::array<Counts, 2> speeds{};
        for (std::size_t j = 0; j < remaining.size(); ++j)
        {
            double eos_volume = 0.;
            for (std::size_t r = 0; r < radii.size(); ++r)
                eos_volume += remaining[j][r] * atom_volume(r, initial_pressures[j]);
            const double alpha = eos_volume / bulk;
            if (std::abs(eos_volume - work_volume[j]) > 1e-5 * eos_volume)
                ++eos_work_differences;
            const double power = rz.mode == RichardsonZakiMode::DirectExponent ? exponent : exponent - 1.;
            const double factor = rz.enabled ? std::pow(1. - alpha, power) : 1.;
            for (std::size_t r = 0; r < radii.size(); ++r)
            {
                const double sample_volume = atom_volume(r, initial_pressures[j]);
                const double radius = std::cbrt(3. * sample_volume / (4. * std::numbers::pi));
                speeds[j][r] = terminal_speed(model, radius, masses[r] / sample_volume) * factor;
                const auto& samples = observations[j][r];
                if (stage < samples.size())
                {
                    const auto& sample = samples[stage];
                    near(sample.alpha, alpha, alpha);
                    near(sample.work_volume, work_volume[j], work_volume[j]);
                    near(sample.weight, remaining[j][r], remaining[j][r]);
                    near(sample.speed, speeds[j][r], speeds[j][r], 5e-10);
                }
            }
        }
        for (std::size_t r = 0; r < radii.size(); ++r)
        {
            const double fraction = h * speeds[0][r] / bulk;
            expected_max_cfl = std::max(expected_max_cfl, fraction);
            const double moved = remaining[0][r] * fraction;
            const double volume = moved * atom_volume(r, initial_pressures[0]);
            remaining[0][r] -= moved;
            remaining[1][r] += moved;
            work_volume[0] -= volume;
            work_volume[1] += volume;
            transferred[r] += moved;
            drift_momentum += moved * masses[r] * speeds[0][r];
        }
        elapsed += h;
    }

    near(elapsed, dt, dt);
    near(result.maximum_cfl, expected_max_cfl, cfl, 5e-10);
    EXPECT_LE(result.maximum_cfl, cfl);
    if (rz.enabled)
        EXPECT_GT(eos_work_differences, 0);
    for (std::size_t c = 0; c < result.state.cells.size(); ++c)
    {
        const auto j = column.layer(c);
        near(column.mesh->cell_volume(static_cast<LO>(c)), depth * target, depth);
        EXPECT_LT(result.mechanical_work_J.at(c) * (target - 1.), 0.);
        for (std::size_t r = 0; r < radii.size(); ++r)
        {
            EXPECT_EQ(observations[j][r].size(), result.euler_stages);
            double moment = remaining[j][r];
            for (std::size_t k = 0; k < moment_width; ++k)
            {
                near(after.owned_cells.at(c).segments.at(r).moments.at(k), moment, moment, 5e-10);
                moment *= coordinates[r];
            }
        }
    }
    if (upward)
    {
        const double mass = std::inner_product(transferred.begin(), transferred.end(), masses.begin(), 0.);
        const double volume = transferred[0] * atom_volume(0, p0) + transferred[1] * atom_volume(1, p0);
        near(upward->mass_kg, mass, mass, 5e-10);
        near(upward->material_volume_m3, volume, volume, 5e-10);
        near(upward->internal_energy_J, mass * moles_per_kg * reference_energy, mass * moles_per_kg * reference_energy,
            5e-10);
        near(upward->drift_momentum[2], drift_momentum, drift_momentum, 5e-10);
        near(upward->momentum[2], mass * velocity[0] + drift_momentum, mass * velocity[0] + drift_momentum, 5e-10);
        for (std::size_t s = 0; s < molar_mass.size(); ++s)
            near(upward->species_moles.at(s), mass * mass_fraction[s] / molar_mass[s], mass * moles_per_kg, 5e-10);
        for (std::size_t r = 0; r < radii.size(); ++r)
        {
            double moment = transferred[r];
            for (const double actual : upward->moments.segment(*column.state.binding.schema, r))
            {
                near(actual, moment, moment, 5e-10);
                moment *= coordinates[r];
            }
        }
    }
    const auto count = initial_counts(0);
    for (std::size_t r = 0; r < radii.size(); ++r)
        transferred[r] = column.sum(upward ? upward->moments.segment(*column.state.binding.schema, r)[0] : 0.);
    EXPECT_GT(transferred[1] / count[1], transferred[0] / count[0]);
    EXPECT_GT(transferred[0], 0.);
    return transferred;
}

TEST(LowMachEqmomPlanarAlgebraicSlip, ClosedKineticHindranceUsesStageBulkAndDonorEosVolume)
{
    for (const double target : {expansion, compression})
    {
        SCOPED_TRACE(target);
        const auto mode = target > 1. ? RichardsonZakiMode::DirectExponent : RichardsonZakiMode::RelativeVelocity;
        const RichardsonZakiOptions rz{.enabled = true, .mode = mode, .constant_exponent = exponent};
        check_transport(target, Drag::Stokes, .004, rz);
    }
}

TEST(LowMachEqmomPlanarAlgebraicSlip, ClosedKineticDragModelsSortAndConserve)
{
    check_transport(expansion, Drag::Stokes);
    check_transport(compression, Drag::SchillerNaumann);
    const auto pure = check_transport(expansion, Drag::Tomiyama1998Pure);
    const auto slightly = check_transport(expansion, Drag::Tomiyama1998SlightlyContaminated);
    const auto fully = check_transport(expansion, Drag::Tomiyama1998FullyContaminated);
    for (std::size_t r = 0; r < radii.size(); ++r)
    {
        EXPECT_GT(pure[r], slightly[r]);
        EXPECT_GT(slightly[r], fully[r]);
    }
}

TEST(LowMachEqmomPlanarAlgebraicSlip, ClosedKineticRollbackAndV13Continuation)
{
    Column live;
    const EqmomRestartBinding binding{EqmomTransportScheme::KineticEuler, false, dt, "two-species ideal gas",
        "closed kinetic Stokes with direct Richardson-Zaki n=3.25", "two-layer Cartesian column"};
    const RichardsonZakiOptions rz{
        .enabled = true, .mode = RichardsonZakiMode::DirectExponent, .constant_exponent = exponent};
    const auto options = live.kinetic(Drag::Stokes, .004, rz);
    const auto before = report_eqmom_state(*live.mesh, live.state);
    const auto pressure = live.pressure(.95);
    auto first = live.advance(expansion, pressure, options);
    check_balance(live, before, first, pressure, check_closed_faces(live, first));
    live.state = std::move(first.state);
    const auto archived = serialize_eqmom_restart(*live.mesh, live.state, binding, &live.motion);
    EXPECT_GE(archived.size(), 24u);
    if (archived.size() >= 24)
    {
        EXPECT_EQ(archived[8], std::byte{13});
        EXPECT_EQ(archived[16], std::byte{7});
    }

    const auto accepted_epoch = live.mesh->geometry_epoch();
    const auto geometry = [&]
    {
        const auto old = live.motion.old_cell_volumes(), next = live.motion.new_cell_volumes();
        const auto sweep = live.motion.face_mesh_fluxes();
        return std::array{std::vector(old.begin(), old.end()), std::vector(next.begin(), next.end()),
            std::vector(sweep.begin(), sweep.end())};
    };
    const auto accepted_geometry = geometry();
    auto invalid = options;
    int calls = 0, bad_cells = 0;
    invalid.slip = [&](const EqmomSlipSample& sample, const EqmomSolverCell& donor)
    {
        ++calls;
        return options.slip(sample, donor);
    };
    auto endpoint = live.pressure(1.02);
    for (std::size_t c = 0; c < endpoint.size(); ++c)
        if (live.layer(c) == 1)
        {
            endpoint[c] = 160000.;
            ++bad_cells;
        }
    EXPECT_EQ(live.sum(bad_cells), 1);
    EXPECT_THROW((void) live.advance(1., endpoint, invalid), std::exception);
    EXPECT_GT(live.sum(calls), 2 * static_cast<int>(radii.size()));
    EXPECT_FALSE(live.motion.has_active_trial());
    EXPECT_EQ(live.mesh->geometry_epoch(), accepted_epoch);
    EXPECT_EQ(geometry(), accepted_geometry);
    near(live.motion.snapshot().surface_elevation(), expansion, 1.);
    EXPECT_EQ(serialize_eqmom_restart(*live.mesh, live.state, binding, &live.motion), archived);

    Column restored;
    const auto initial_archive = serialize_eqmom_restart(*restored.mesh, restored.state, binding, &restored.motion);
    for (const auto member : {&EqmomRestartBinding::transport_revision, &EqmomRestartBinding::eos_revision,
             &EqmomRestartBinding::motion_revision})
    {
        auto mismatch = binding;
        ++(mismatch.*member);
        EXPECT_THROW((void) restore_eqmom_restart(*restored.mesh, archived, restored.state, mismatch, &restored.motion),
            std::exception);
        EXPECT_EQ(serialize_eqmom_restart(*restored.mesh, restored.state, binding, &restored.motion), initial_archive);
    }
    auto different_drag = binding;
    different_drag.transport_identity = "closed kinetic Schiller-Naumann with direct Richardson-Zaki n=3.25";
    EXPECT_THROW(
        (void) restore_eqmom_restart(*restored.mesh, archived, restored.state, different_drag, &restored.motion),
        std::exception);
    EXPECT_EQ(serialize_eqmom_restart(*restored.mesh, restored.state, binding, &restored.motion), initial_archive);
    restore_eqmom_restart(*restored.mesh, archived, restored.state, binding, &restored.motion);
    near(restored.motion.snapshot().surface_elevation(), expansion, 1.);
    EXPECT_EQ(serialize_eqmom_restart(*restored.mesh, restored.state, binding, &restored.motion), archived);

    const auto live_before = report_eqmom_state(*live.mesh, live.state);
    const auto resumed_before = report_eqmom_state(*restored.mesh, restored.state);
    endpoint = live.pressure(1.02);
    const auto a = live.advance(1., endpoint, options);
    const auto b = restored.advance(1., endpoint, restored.kinetic(Drag::Stokes, .004, rz));
    const auto live_after = check_balance(live, live_before, a, endpoint, check_closed_faces(live, a));
    const auto resumed_after = check_balance(restored, resumed_before, b, endpoint, check_closed_faces(restored, b));
    EXPECT_EQ(a.euler_stages, b.euler_stages);
    near(a.maximum_cfl, b.maximum_cfl, .004);
    for (std::size_t c = 0; c < a.state.cells.size(); ++c)
    {
        const auto& original = live_after.owned_cells.at(c);
        const auto& resumed = resumed_after.owned_cells.at(c);
        near(a.mechanical_work_J.at(c), b.mechanical_work_J.at(c), p0 * original.eos_volume_m3);
        near(original.eos_volume_m3, resumed.eos_volume_m3, original.eos_volume_m3);
        near(original.temperature_K, resumed.temperature_K, t0);
        for (std::size_t r = 0; r < radii.size(); ++r)
            for (std::size_t k = 0; k < moment_width; ++k)
            {
                const double expected = original.segments.at(r).moments.at(k);
                near(resumed.segments.at(r).moments.at(k), expected, expected);
            }
    }
}
} // namespace
} // namespace SimpleFluid::Reacting
