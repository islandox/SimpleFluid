/** Algebraic drag and hindrance through the native prescribed planar EQMOM cap. */
#include "solvers/LowMachQbmmAlgebraicSlip.hh"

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
using Model = AlgebraicBubbleSlipModel;
using Scheme = EqmomTransportScheme;
using RadiusMode = AlgebraicFamilyRadiusMode;
using WallPolicy = AlgebraicWallPolicy;
using RzMode = RichardsonZakiMode;

constexpr double p0 = 101325., t0 = 330., gas_constant = 8.31446261815324, cv = 20., u0 = -200.;
constexpr double rho_l = 998., viscosity = .001, tension = .072, gravity = 9.81;
constexpr double dt = .0625, first_surface = 1.0625, low_stock = 48., high_stock = 144.;
constexpr double conservation_tolerance = 1e-12, slip_tolerance = 2e-10;
// The smaller atom distinguishes the three Tomiyama laws before the deformation branches coincide.
constexpr std::array radius{.0004, .0008}, count{240000., 80000.};
constexpr std::array molar_mass{.028, .032}, mass_fraction{.7, .3};
constexpr double moles_per_kg = mass_fraction[0] / molar_mass[0] + mass_fraction[1] / molar_mass[1];
constexpr double rho_g = p0 / (moles_per_kg * gas_constant * t0);
constexpr std::size_t layers = 4, moment_width = 3;
constexpr double depth = 1. / layers;
constexpr char cap[] = "zmax";

constexpr double sphere_volume(double r)
{
    return (4. * std::numbers::pi / 3.) * r * r * r;
}

constexpr double mass_scale = rho_g * sphere_volume(radius[0]);

AlgebraicEqmomLiquidProperties liquid(Model model)
{
    const bool needs_tension = model != Model::Stokes && model != Model::SchillerNaumann;
    return {AlgebraicLiquidProperties{rho_l, viscosity, needs_tension ? std::optional{tension} : std::nullopt}};
}

AlgebraicSlipOptions drag_options(Model model, std::optional<RzMode> rz = {})
{
    return {.model = model,
        .gravity_m_per_s2 = {0., 0., -gravity},
        .richardson_zaki = {.enabled = rz.has_value(),
            .mode = rz.value_or(RzMode::RelativeVelocity),
            .constant_exponent = 4.},
        .relative_tolerance = 1e-12};
}

double terminal_speed(Model model, double r)
{
    if (model == Model::Stokes)
        return 2. * (rho_l - rho_g) * gravity * r * r / (9. * viscosity);

    // Solve the force balance directly in speed space, independently of the provider's Reynolds solve.
    const double reynolds_per_speed = 2. * rho_l * r / viscosity;
    const double eo = 4. * (rho_l - rho_g) * gravity * r * r / tension;
    const double deformation = 8. * eo / (3. * (eo + 4.));
    const double target = 8. * r * gravity / 3. * (model == Model::Celata2007 ? 1. : (rho_l - rho_g) / rho_l);
    double lower = 0., upper = 2.;
    for (int iteration = 0; iteration < 56; ++iteration)
    {
        const double speed = std::midpoint(lower, upper);
        const double correction = 1. + .15 * std::pow(reynolds_per_speed * speed, .687);
        double numerator = 24. * correction;
        if (model == Model::Tomiyama1998Pure)
            numerator = std::min(16. * correction, 48.);
        if (model == Model::Tomiyama1998SlightlyContaminated)
            numerator = std::min(numerator, 72.);
        const double inertial = model == Model::SchillerNaumann ? .44 : deformation;
        const double drag_times_speed_squared =
            std::max(numerator * speed / reynolds_per_speed, inertial * speed * speed);
        if (drag_times_speed_squared < target)
            lower = speed;
        else
            upper = speed;
    }
    return std::midpoint(lower, upper);
}

double hindered_speed(Model model, double r, double alpha, std::optional<RzMode> rz)
{
    const double exponent = !rz ? 0. : *rz == RzMode::RelativeVelocity ? 3. : 4.;
    return terminal_speed(model, r) * std::pow(1. - alpha, exponent);
}

void near(double actual, double expected, double scale, double relative = conservation_tolerance)
{
    EXPECT_NEAR(actual, expected, relative * std::abs(scale));
}

struct Inventory
{
    std::array<double, radius.size() * moment_width> moments{};
    std::array<double, molar_mass.size()> moles{};
    double mass = 0., energy = 0., volume = 0.;

    Inventory& operator+=(const Inventory& rhs)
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

Inventory atoms(const std::array<double, radius.size()>& weights)
{
    Inventory stock;
    for (std::size_t r = 0; r < radius.size(); ++r)
    {
        // Normalize the point masses on [.5, 2] and [2, 10] in units of the small mass.
        const double coordinate = r == 0 ? 1. / 3. : 3. / 4.;
        double moment = weights[r];
        for (std::size_t k = 0; k < moment_width; ++k)
        {
            stock.moments[r * moment_width + k] = moment;
            moment *= coordinate;
        }
        stock.volume += weights[r] * sphere_volume(radius[r]);
    }
    stock.mass = rho_g * stock.volume;
    for (std::size_t s = 0; s < stock.moles.size(); ++s)
        stock.moles[s] = stock.mass * mass_fraction[s] / molar_mass[s];
    stock.energy = stock.mass * moles_per_kg * u0;
    return stock;
}

void check_stock(const Inventory& actual, const Inventory& expected, const Inventory& scale,
    double relative = conservation_tolerance)
{
    for (std::size_t k = 0; k < expected.moments.size(); ++k)
    {
        SCOPED_TRACE(k);
        near(actual.moments[k], expected.moments[k], scale.moments[k], relative);
    }
    for (std::size_t s = 0; s < expected.moles.size(); ++s)
        near(actual.moles[s], expected.moles[s], scale.moles[s], relative);
    near(actual.mass, expected.mass, scale.mass, relative);
    near(actual.energy, expected.energy, scale.energy, relative);
    near(actual.volume, expected.volume, scale.volume, relative);
}

Inventory packet_stock(const EqmomSolverPacket& packet)
{
    Inventory stock;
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

void check_zero_packet(const EqmomSolverPacket& packet)
{
    check_stock(packet_stock(packet), {}, {});
    for (const double component : packet.momentum)
        EXPECT_EQ(component, 0.);
    for (const double component : packet.drift_momentum)
        EXPECT_EQ(component, 0.);
}

Inventory inventory(const EqmomStateReport& report)
{
    Inventory stock;
    for (std::size_t r = 0; r < radius.size(); ++r)
        std::ranges::copy(report.segments.at(r).moments, stock.moments.begin() + r * moment_width);
    std::ranges::copy(report.species_moles, stock.moles.begin());
    stock.mass = report.mass_kg;
    stock.energy = report.internal_energy_J;
    stock.volume = report.eos_volume_m3;
    return stock;
}

EqmomSolverBinding make_binding(std::vector<EqmomSegmentSpec> segments)
{
    const auto catalog = std::make_shared<const SpeciesCatalog>(
        std::vector<SpeciesDefinition>{{47, "G", molar_mass[0], {{"G", 1}}, {SpeciesPhase::Dispersed}},
            {48, "H", molar_mass[1], {{"H", 1}}, {SpeciesPhase::Dispersed}}});
    constexpr char family[] = "Algebraic planar gas";
    const auto lower = segments.front().lower_mass_kg == 0. ? EqmomLowerBoundaryPolicy::OpenZero
                                                            : EqmomLowerBoundaryPolicy::ClosedPhysicalMinimum;
    const auto upper = std::isfinite(segments.back().upper_mass_kg) ? EqmomUpperBoundaryPolicy::FiniteOutletRequired
                                                                    : EqmomUpperBoundaryPolicy::Unbounded;
    return {std::make_shared<const EqmomPopulationSchema>(catalog, catalog->fingerprint(), family,
                LowMachMixtureSolver::PhaseRoleDescriptor{LowMachMixtureSolver::PhaseRole::DispersedGas, family},
                mass_scale, std::vector<EqmomMassFraction>{{47, mass_fraction[0]}, {48, mass_fraction[1]}},
                std::move(segments), lower, upper),
        make_ideal_gas_mixture(catalog, {{cv, t0, u0}, {cv, t0, u0}}, {250., 400., 50000., 150000.},
            EnergyConvention::IncludesFormationEnergy, gas_constant),
        {}, {}, {}};
}

EqmomSolverBinding make_binding(bool mixed = false)
{
    const EqmomSegmentSpec first =
        mixed ? EqmomSegmentSpec{0., 2. * mass_scale, EqmomKernelKind::Beta, 2, 3, 1,
                    EqmomCoordinateKind::CubeRootPhysicalMass}
              : EqmomSegmentSpec{.5 * mass_scale, 2. * mass_scale, EqmomKernelKind::Beta, 1, 3, 1};
    return make_binding({first, {2. * mass_scale, 10. * mass_scale, EqmomKernelKind::Beta, 1, 3, 2}});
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

struct Vessel
{
    std::shared_ptr<EqmomMesh> mesh = make_mesh();
    EqmomPlanarMotion motion{mesh};
    EqmomSolverState state{make_binding()};
    EqmomFaceField carrier{mesh, 0., "Algebraic prescribed absolute flux"};

    explicit Vessel(double loading = low_stock)
    {
        const auto ranks = mesh->owned_cell_map()->getComm()->getSize();
        if (const auto* expected = std::getenv("SIMPLEFLUID_EQMOM_PLANAR_ALGEBRAIC_RANKS"))
            EXPECT_EQ(ranks, std::stoi(expected));
        const int empty = sum(static_cast<int>(mesh->num_owned_cells() == 0));
        EXPECT_EQ(empty, ranks / 2);
        EXPECT_EQ(sum(static_cast<int>(mesh->num_owned_cells())), static_cast<int>(layers));
        testing::Test::RecordProperty("mpi_ranks", ranks);
        testing::Test::RecordProperty("empty_owners", empty);

        const auto stock = atoms({loading * count[0], loading * count[1]});
        const EqmomExpandedMoments moments{{stock.moments.begin(), stock.moments.end()}};
        for (std::size_t c = 0; c < mesh->num_owned_cells(); ++c)
        {
            EqmomSolverCell cell;
            cell.species_moles.assign(stock.moles.begin(), stock.moles.end());
            cell.number = stock.moments[0] + stock.moments[moment_width];
            cell.internal_energy_J = stock.energy;
            cell.advected_material_volume_m3 = stock.volume;
            cell.shape = eqmom_pack_moments(*state.binding.schema, cell.number, cell.species_moles, moments);
            cell.velocity = {0., 0., -.125};
            cell.temperature_seed_K = t0;
            cell.carrier_pressure_pa = p0;
            state.cells.push_back(std::move(cell));
        }
    }

    std::size_t layer(std::size_t c) const
    {
        // This Cartesian column has unit cross-sectional area and uniformly stretched layers.
        const auto cell = static_cast<LO>(c);
        return static_cast<std::size_t>(mesh->cell_centroid(cell).z / mesh->cell_volume(cell));
    }

    template<class Value> Value sum(Value local) const
    {
        Value total{};
        Teuchos::reduceAll(*mesh->owned_cell_map()->getComm(), Teuchos::REDUCE_SUM, 1, &local, &total);
        return total;
    }

    Inventory sum(Inventory local) const
    {
        Inventory total;
        const auto& comm = *mesh->owned_cell_map()->getComm();
        Teuchos::reduceAll(comm, Teuchos::REDUCE_SUM, static_cast<int>(local.moments.size()), local.moments.data(),
            total.moments.data());
        Teuchos::reduceAll(
            comm, Teuchos::REDUCE_SUM, static_cast<int>(local.moles.size()), local.moles.data(), total.moles.data());
        const std::array scalars{local.mass, local.energy, local.volume};
        std::array<double, scalars.size()> global{};
        Teuchos::reduceAll(comm, Teuchos::REDUCE_SUM, static_cast<int>(scalars.size()), scalars.data(), global.data());
        total.mass = global[0];
        total.energy = global[1];
        total.volume = global[2];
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
            const bool below_cap = mesh->is_interior_face(face) && std::abs(z - (1. - depth)) < 1e-12;
            carrier.set_owned_value(face, sweep + (below_cap ? relative_below_cap * area : 0.));
        }
        carrier.sync_ghosts();
    }

    Inventory stock() const { return inventory(report_eqmom_state(*mesh, state)); }

    EqmomSolverOptions kinetic(Model model, std::optional<RzMode> rz = {}) const
    {
        EqmomSolverOptions options{.scheme = Scheme::KineticEuler};
        options.slip = make_algebraic_eqmom_sample_slip(state.binding, liquid(model), drag_options(model, rz));
        return options;
    }

    EqmomPlanarEscapeResult advance(double target, double pressure, EqmomSolverOptions options, bool escape = true)
    {
        const std::vector pressures(state.cells.size(), pressure);
        options.planar_carrier_pressures_pa = pressures;
        if (escape)
            return advance_eqmom_planar_ale_with_escape(carrier, state, motion, target, dt, cap, options);
        return {advance_eqmom_planar_ale(carrier, state, motion, target, dt, options), {}};
    }
};

struct Interval
{
    Inventory escaped;
    double work = 0., eos_volume_change = 0.;
};

Interval check_balance(const Vessel& vessel, const Inventory& before, const EqmomPlanarEscapeResult& result,
    double target, double pressure, bool escape = true)
{
    const auto& advance = result.advance;
    EXPECT_FALSE(vessel.motion.has_active_trial());
    near(vessel.motion.snapshot().surface_elevation(), target, target);
    EXPECT_EQ(advance.state.step, vessel.state.step + 1);
    near(advance.state.time_s, vessel.state.time_s + dt, dt);
    EXPECT_EQ(advance.owned_faces.size(), vessel.mesh->num_owned_faces());
    EXPECT_EQ(advance.mechanical_work_J.size(), advance.state.cells.size());

    Inventory local_escape;
    std::vector<std::size_t> expected_rows;
    for (const auto face : vessel.carrier.owned_face_ids())
    {
        if (!vessel.mesh->is_geometry_exterior_face(face))
            continue;
        const auto row = vessel.carrier.owned_row(face);
        const auto& receipt = advance.owned_faces.at(row);
        check_zero_packet(receipt.backward);
        if (escape && vessel.mesh->face_area_vector(face).z > 0.)
        {
            expected_rows.push_back(row);
            local_escape += packet_stock(receipt.forward);
            EXPECT_LT(receipt.forward.internal_energy_J, 0.);
            EXPECT_GT(receipt.forward.material_volume_m3, 0.);
        }
        else
            check_zero_packet(receipt.forward);
    }
    EXPECT_EQ(result.top_face_rows, expected_rows);
    EXPECT_EQ(vessel.sum(static_cast<int>(expected_rows.size())), static_cast<int>(escape));
    const auto escaped = vessel.sum(local_escape);

    const auto report = report_eqmom_state(*vessel.mesh, advance.state);
    auto after = inventory(report);
    const double work =
        vessel.sum(std::accumulate(advance.mechanical_work_J.begin(), advance.mechanical_work_J.end(), 0.));
    const double volume_change = after.volume - report.advected_material_volume_m3;
    near(work, -pressure * volume_change, p0 * before.volume);
    for (std::size_t c = 0; c < advance.state.cells.size(); ++c)
    {
        const auto& cell = advance.state.cells[c];
        const double moles = std::accumulate(cell.species_moles.begin(), cell.species_moles.end(), 0.);
        const double temperature = t0 + (cell.internal_energy_J / moles - u0) / cv;
        const double volume = moles * gas_constant * temperature / pressure;
        near(vessel.mesh->cell_volume(static_cast<LO>(c)), depth * target, depth);
        near(cell.carrier_pressure_pa, pressure, pressure);
        near(cell.temperature_seed_K, temperature, t0);
        near(report.owned_cells.at(c).eos_volume_m3, volume, volume);
        near(advance.mechanical_work_J.at(c), -pressure * (volume - cell.advected_material_volume_m3), p0 * volume);
    }
    after.volume = report.advected_material_volume_m3;
    after.energy -= work;
    after += escaped;
    check_stock(after, before, before);
    return {escaped, work, volume_change};
}

TEST(LowMachEqmomPlanarAlgebraicSlip, MixedCoordinateCapEscapeUsesPhysicalSampleKgAndVolumes)
{
    Vessel vessel;
    vessel.state.binding = make_binding(true);
    const auto& schema = *vessel.state.binding.schema;
    const std::array weights{low_stock * count[0], low_stock * count[1]};
    const std::array kg{rho_g * sphere_volume(radius[0]), rho_g * sphere_volume(radius[1])};
    const std::array coordinate{std::cbrt(kg[0] / (2 * mass_scale)), (kg[1] - 2 * mass_scale) / (8 * mass_scale)};
    EqmomExpandedMoments moments{std::vector<double>(schema.total_moment_width())};
    for (std::size_t r = 0; r < weights.size(); ++r)
    {
        auto term = weights[r];
        for (double& value : moments.segment(schema, r))
        {
            value = term;
            term *= coordinate[r];
        }
    }
    for (auto& cell : vessel.state.cells)
        cell.shape = eqmom_pack_moments(schema, cell.number, cell.species_moles, moments);
    const double initial_kg = weights[0] * kg[0] + weights[1] * kg[1];
    const double alpha = (initial_kg / rho_g) / depth;
    constexpr auto model = Model::SchillerNaumann;
    const std::array escaped_count{weights[0] * dt * hindered_speed(model, radius[0], alpha, {}) / depth,
        weights[1] * dt * hindered_speed(model, radius[1], alpha, {}) / depth};
    const double expected_kg = escaped_count[0] * kg[0] + escaped_count[1] * kg[1];

    vessel.flux(first_surface);
    const auto result = vessel.advance(first_surface, p0, vessel.kinetic(model));
    double local_kg = 0;
    for (const auto row : result.top_face_rows)
    {
        const auto& face = result.advance.owned_faces.at(row);
        const auto& packet = face.forward;
        near(packet.mass_kg, expected_kg, expected_kg, slip_tolerance);
        near(packet.material_volume_m3, expected_kg / rho_g, expected_kg / rho_g, slip_tolerance);
        EXPECT_EQ(face.backward.mass_kg, 0.);
        EXPECT_EQ(packet.moments.moments.size(), 8u);
        for (std::size_t r = 0; r < weights.size(); ++r)
        {
            const auto block = packet.moments.segment(schema, r);
            for (std::size_t k = 0; k < block.size(); ++k)
            {
                const double expected = escaped_count[r] * std::pow(coordinate[r], k);
                near(block[k], expected, expected, slip_tolerance);
            }
        }
        local_kg += packet.mass_kg;
    }
    near(vessel.sum(local_kg), expected_kg, expected_kg, slip_tolerance);
    const auto report = report_eqmom_state(*vessel.mesh, result.advance.state);
    near(report.moment_mass_kg + expected_kg, layers * initial_kg, layers * initial_kg);
}

TEST(LowMachEqmomPlanarAlgebraicSlip, OverlapBandsKeepTheirLabelsThroughMovingCapEscape)
{
    Vessel vessel;
    constexpr auto cubic = EqmomCoordinateKind::CubeRootPhysicalMass;
    vessel.state.binding = make_binding(
        make_eqmom_overlapping_segments(EqmomSegmentSpec{0., 8. * mass_scale, EqmomKernelKind::Beta, 2, 3, 1, cubic},
            EqmomSegmentSpec{8. * mass_scale, std::numeric_limits<double>::infinity(), EqmomKernelKind::ShiftedGamma, 2,
                3, 2, cubic}));
    const auto& schema = *vessel.state.binding.schema;
    ASSERT_TRUE(schema.has_overlap());

    // Both radii lie in the common root-mass band [1.5, 2]. The smaller
    // stock is labeled Beta and the larger Gamma, despite both assigning
    // to Beta when unlabeled. The physical drag law sorts them by size.
    constexpr std::array roots{1.75, 1.9375}, local{roots[0] / 2, roots[1] - 1.5};
    constexpr std::array weights{low_stock * count[0], low_stock * count[1]};
    std::array<double, 2> radii{}, kg{};
    double cell_volume = 0., cell_mass = 0.;
    EqmomExpandedMoments initial{std::vector<double>(schema.total_moment_width())};
    for (std::size_t r = 0; r < roots.size(); ++r)
    {
        radii[r] = radius.front() * roots[r];
        const double volume = sphere_volume(radii[r]);
        kg[r] = rho_g * volume;
        EXPECT_TRUE(schema.segment_supports_mass(0, kg[r]));
        EXPECT_TRUE(schema.segment_supports_mass(1, kg[r]));
        EXPECT_EQ(schema.owning_segment(kg[r]), 0u);
        cell_volume += weights[r] * volume;
        cell_mass += weights[r] * kg[r];
        double term = weights[r];
        for (double& order : initial.segment(schema, r))
        {
            order = term;
            term *= local[r];
        }
    }
    const std::array moles{cell_mass * mass_fraction[0] / molar_mass[0], cell_mass * mass_fraction[1] / molar_mass[1]};
    const double cell_count = weights[0] + weights[1], cell_energy = (moles[0] + moles[1]) * u0;
    const auto shape = eqmom_pack_moments(schema, cell_count, moles, initial);
    for (auto& cell : vessel.state.cells)
    {
        cell.number = cell_count;
        cell.species_moles.assign(moles.begin(), moles.end());
        cell.shape = shape;
        cell.internal_energy_J = cell_energy;
        cell.advected_material_volume_m3 = cell_volume;
    }

    constexpr auto model = Model::SchillerNaumann;
    constexpr auto hindrance = RzMode::RelativeVelocity;
    const std::array speed{hindered_speed(model, radii[0], cell_volume / depth, hindrance),
        hindered_speed(model, radii[1], cell_volume / depth, hindrance)};
    const std::array escaped{dt * speed[0] / depth * weights[0], dt * speed[1] / depth * weights[1]};
    const double expected_kg = kg[0] * escaped[0] + kg[1] * escaped[1];
    EXPECT_GT(escaped[1] / weights[1], escaped[0] / weights[0]);
    EXPECT_GT(escaped[0], 0.);

    constexpr double pressure = .98 * p0;
    vessel.flux(first_surface);
    const auto result = vessel.advance(first_surface, pressure, vessel.kinetic(model, hindrance));
    const auto& advance = result.advance;
    EXPECT_EQ(vessel.sum(static_cast<int>(result.top_face_rows.size())), 1);
    EXPECT_EQ(advance.euler_stages, 1u);
    near(vessel.motion.snapshot().surface_elevation(), first_surface, first_surface);
    double owned_escape_kg = 0.;
    for (const auto row : result.top_face_rows)
    {
        const auto& face = advance.owned_faces.at(row);
        EXPECT_EQ(face.backward.mass_kg, 0.);
        const auto& packet = face.forward;
        near(packet.mass_kg, expected_kg, expected_kg, slip_tolerance);
        near(packet.material_volume_m3, expected_kg / rho_g, expected_kg / rho_g, slip_tolerance);
        near(
            packet.internal_energy_J, expected_kg * moles_per_kg * u0, expected_kg * moles_per_kg * u0, slip_tolerance);
        for (std::size_t s = 0; s < moles.size(); ++s)
            near(packet.species_moles.at(s), expected_kg * mass_fraction[s] / molar_mass[s],
                expected_kg * mass_fraction[s] / molar_mass[s], slip_tolerance);
        for (std::size_t r = 0; r < roots.size(); ++r)
        {
            double expected = escaped[r];
            for (double order : packet.moments.segment(schema, r))
            {
                near(order, expected, expected, slip_tolerance);
                expected *= local[r];
            }
        }
        const double drift = escaped[0] * kg[0] * speed[0] + escaped[1] * kg[1] * speed[1];
        near(packet.drift_momentum[2], drift, drift, slip_tolerance);
        owned_escape_kg += packet.mass_kg;
    }

    const double escaped_kg = vessel.sum(owned_escape_kg);
    const auto after = report_eqmom_state(*vessel.mesh, advance.state);
    near(after.mass_kg + escaped_kg, layers * cell_mass, layers * cell_mass);
    for (std::size_t s = 0; s < moles.size(); ++s)
        near(after.species_moles[s] + escaped_kg * mass_fraction[s] / molar_mass[s], layers * moles[s],
            layers * moles[s]);
    for (std::size_t r = 0; r < roots.size(); ++r)
    {
        near(after.segments[r].mass_kg, (layers * weights[r] - escaped[r]) * kg[r], layers * weights[r] * kg[r],
            slip_tolerance);
        double expected = layers * weights[r] - escaped[r];
        for (double order : after.segments[r].moments)
        {
            near(order, expected, expected, slip_tolerance);
            expected *= local[r];
        }
    }
    near(after.number + escaped[0] + escaped[1], layers * cell_count, layers * cell_count, slip_tolerance);
    const double work =
        vessel.sum(std::accumulate(advance.mechanical_work_J.begin(), advance.mechanical_work_J.end(), 0.));
    near(work, -pressure * (after.eos_volume_m3 - after.advected_material_volume_m3), p0 * layers * cell_volume);
    near(after.internal_energy_J + escaped_kg * moles_per_kg * u0 - work, layers * cell_energy, layers * cell_energy);
    near(after.advected_material_volume_m3 + escaped_kg / rho_g, layers * cell_volume, layers * cell_volume);
}

TEST(LowMachEqmomPlanarAlgebraicSlip, KineticMovingEscapeResolvesDragAndHindranceBySize)
{
    constexpr std::array models{Model::Celata2007, Model::Stokes, Model::SchillerNaumann, Model::Tomiyama1998Pure,
        Model::Tomiyama1998SlightlyContaminated, Model::Tomiyama1998FullyContaminated};
    constexpr std::array<std::optional<RzMode>, 3> modes{
        std::nullopt, RzMode::RelativeVelocity, RzMode::DirectExponent};
    for (const auto model : models)
    {
        SCOPED_TRACE(static_cast<int>(model));
        std::array<std::array<double, radius.size()>, modes.size()> low_normalized{};
        for (const double loading : {low_stock, high_stock})
        {
            SCOPED_TRACE(loading);
            const std::array weights{loading * count[0], loading * count[1]};
            const auto initial_cell = atoms(weights);
            const double alpha = initial_cell.volume / depth;
            std::array<std::array<double, radius.size()>, modes.size()> normalized{};
            for (std::size_t i = 0; i < modes.size(); ++i)
            {
                SCOPED_TRACE(i);
                Vessel vessel(loading);
                const auto before = vessel.stock();
                vessel.flux(first_surface);
                const auto result = vessel.advance(first_surface, .98 * p0, vessel.kinetic(model, modes[i]));
                EXPECT_EQ(result.advance.euler_stages, 1u);
                EXPECT_EQ(result.advance.substep_durations_s.size(), 1u);
                const auto [escaped, work, volume_change] =
                    check_balance(vessel, before, result, first_surface, .98 * p0);
                EXPECT_LT(work, 0.);
                EXPECT_GT(volume_change, 0.);

                const std::array speeds{hindered_speed(model, radius[0], alpha, modes[i]),
                    hindered_speed(model, radius[1], alpha, modes[i])};
                const auto expected = atoms({weights[0] * dt * speeds[0] / depth, weights[1] * dt * speeds[1] / depth});
                check_stock(escaped, expected, expected, slip_tolerance);
                near(result.advance.maximum_cfl, dt * speeds[1] / depth, dt * speeds[1] / depth, slip_tolerance);
                for (std::size_t r = 0; r < radius.size(); ++r)
                    normalized[i][r] = escaped.moments[r * moment_width] / weights[r];
                EXPECT_GT(normalized[i][1], normalized[i][0]);
                EXPECT_GT(normalized[i][0], 0.);

                const double drift_momentum =
                    rho_g * (expected.moments[0] * sphere_volume(radius[0]) * speeds[0] +
                                expected.moments[moment_width] * sphere_volume(radius[1]) * speeds[1]);
                for (const auto row : result.top_face_rows)
                {
                    const auto& packet = result.advance.owned_faces.at(row).forward;
                    near(packet.drift_momentum[2], drift_momentum, drift_momentum, slip_tolerance);
                    near(packet.momentum[2], drift_momentum - .125 * expected.mass,
                        drift_momentum + .125 * expected.mass, slip_tolerance);
                }
            }
            for (std::size_t r = 0; r < radius.size(); ++r)
            {
                EXPECT_GT(normalized[0][r], normalized[1][r]);
                EXPECT_GT(normalized[1][r], normalized[2][r]);
                if (loading == high_stock)
                {
                    near(normalized[0][r], low_normalized[0][r], low_normalized[0][r], slip_tolerance);
                    EXPECT_LT(normalized[1][r], low_normalized[1][r]);
                    EXPECT_LT(normalized[2][r], low_normalized[2][r]);
                }
            }
            low_normalized = normalized;
        }
    }
}

TEST(LowMachEqmomPlanarAlgebraicSlip, KineticMovingEscapeRestartsAndRollsBackSingleOwnerFailure)
{
    constexpr auto model = Model::Tomiyama1998Pure;
    constexpr auto mode = RzMode::RelativeVelocity;
    const EqmomRestartBinding binding{Scheme::KineticEuler, false, dt, "Two-species ideal algebraic gas",
        "Tomiyama1998Pure Richardson-Zaki relative n=4 kinetic absorbing zmax", "Unit Cartesian column"};
    Vessel live;
    const auto initial = live.stock();
    const auto kinetic = live.kinetic(model, mode);
    live.flux(first_surface);
    auto first = live.advance(first_surface, .98 * p0, kinetic);
    auto receiver = check_balance(live, initial, first, first_surface, .98 * p0);
    live.state = std::move(first.advance.state);

    const auto checkpoint = serialize_eqmom_restart(*live.mesh, live.state, binding, &live.motion);
    const auto accepted_epoch = live.mesh->geometry_epoch();
    const auto geometry_interval = [&]
    {
        const auto old_volumes = live.motion.old_cell_volumes();
        const auto new_volumes = live.motion.new_cell_volumes();
        const auto sweep = live.motion.face_mesh_fluxes();
        return std::array{std::vector(old_volumes.begin(), old_volumes.end()),
            std::vector(new_volumes.begin(), new_volumes.end()), std::vector(sweep.begin(), sweep.end())};
    };
    const auto accepted_interval = geometry_interval();

    auto invalid = kinetic;
    int samples_evaluated = 0, invalid_pressures = 0;
    invalid.slip = [&](const EqmomSlipSample& sample, const EqmomSolverCell& donor)
    {
        ++samples_evaluated;
        return kinetic.slip(sample, donor);
    };
    std::vector pressures(live.state.cells.size(), p0);
    for (std::size_t c = 0; c < pressures.size(); ++c)
        if (live.layer(c) == layers - 1)
        {
            pressures[c] = 160000.;
            ++invalid_pressures;
        }
    EXPECT_EQ(live.sum(invalid_pressures), 1);
    EXPECT_EQ(live.sum(static_cast<int>(invalid_pressures > 0)), 1);
    invalid.planar_carrier_pressures_pa = pressures;
    live.flux(1.03125);
    EXPECT_THROW(
        (void) advance_eqmom_planar_ale_with_escape(live.carrier, live.state, live.motion, 1.03125, dt, cap, invalid),
        std::exception);
    EXPECT_GT(live.sum(samples_evaluated), 0);
    EXPECT_FALSE(live.motion.has_active_trial());
    EXPECT_EQ(live.mesh->geometry_epoch(), accepted_epoch);
    near(live.motion.snapshot().surface_elevation(), first_surface, first_surface);
    EXPECT_EQ(geometry_interval(), accepted_interval);
    EXPECT_EQ(serialize_eqmom_restart(*live.mesh, live.state, binding, &live.motion), checkpoint);

    Vessel restored;
    auto closed_binding = binding;
    closed_binding.transport_identity = "Tomiyama1998Pure Richardson-Zaki relative n=4 kinetic closed";
    EXPECT_THROW(restore_eqmom_restart(*restored.mesh, checkpoint, restored.state, closed_binding, &restored.motion),
        std::exception);
    near(restored.motion.snapshot().surface_elevation(), 1., 1.);
    EXPECT_EQ(restored.state.step, 0u);
    restore_eqmom_restart(*restored.mesh, checkpoint, restored.state, binding, &restored.motion);
    near(restored.motion.snapshot().surface_elevation(), first_surface, first_surface);

    auto restored_receiver = receiver;
    for (const auto& [surface, endpoint_pressure] : {std::pair{1.03125, 1.01 * p0}, std::pair{1.09375, .99 * p0}})
    {
        SCOPED_TRACE(surface);
        const auto before = live.stock();
        const auto restored_before = restored.stock();
        check_stock(restored_before, before, before);
        const double old_surface = live.motion.snapshot().surface_elevation();
        const double expected_work_sign = surface < old_surface ? 1. : -1.;
        live.flux(surface);
        restored.flux(surface);
        auto a = live.advance(surface, endpoint_pressure, kinetic);
        auto b = restored.advance(surface, endpoint_pressure, restored.kinetic(model, mode));
        const auto accepted = check_balance(live, before, a, surface, endpoint_pressure);
        const auto resumed = check_balance(restored, restored_before, b, surface, endpoint_pressure);
        EXPECT_GT(accepted.work * expected_work_sign, 0.);
        EXPECT_GT(accepted.escaped.mass, 0.);
        EXPECT_EQ(a.top_face_rows, b.top_face_rows);
        EXPECT_EQ(a.advance.owned_faces.size(), b.advance.owned_faces.size());
        for (std::size_t f = 0; f < a.advance.owned_faces.size(); ++f)
        {
            const auto& x = a.advance.owned_faces.at(f);
            const auto& y = b.advance.owned_faces.at(f);
            check_stock(packet_stock(y.forward), packet_stock(x.forward), before);
            check_stock(packet_stock(y.backward), packet_stock(x.backward), before);
        }
        receiver.escaped += accepted.escaped;
        receiver.work += accepted.work;
        receiver.eos_volume_change += accepted.eos_volume_change;
        restored_receiver.escaped += resumed.escaped;
        restored_receiver.work += resumed.work;
        restored_receiver.eos_volume_change += resumed.eos_volume_change;
        live.state = std::move(a.advance.state);
        restored.state = std::move(b.advance.state);
        EXPECT_EQ(live.state.step, restored.state.step);
        near(restored.state.time_s, live.state.time_s, live.state.time_s);
        const auto accepted_stock = live.stock();
        const auto resumed_stock = restored.stock();
        check_stock(resumed_stock, accepted_stock, before);
    }

    check_stock(restored_receiver.escaped, receiver.escaped, initial);
    near(restored_receiver.work, receiver.work, p0 * initial.volume);
    near(restored_receiver.eos_volume_change, receiver.eos_volume_change, initial.volume);
    auto remaining = live.stock();
    remaining.energy -= receiver.work;
    remaining.volume -= receiver.eos_volume_change;
    remaining += receiver.escaped;
    check_stock(remaining, initial, initial);
}

TEST(LowMachEqmomPlanarAlgebraicSlip, SuppliedFamilyMeansAndWallPolicyOnBothPlanarPaths)
{
    const std::array weights{low_stock * count[0], low_stock * count[1]};
    const auto initial_cell = atoms(weights);
    const double sum_r2 = weights[0] * radius[0] * radius[0] + weights[1] * radius[1] * radius[1];
    const double alpha = initial_cell.volume / depth;
    for (const auto scheme : {Scheme::RealizableLinearSSPRK2, Scheme::TvdMc})
        for (const auto mode : {RadiusMode::VolumeMean, RadiusMode::SauterMean})
            for (const auto model : {Model::SchillerNaumann, Model::Tomiyama1998Pure})
                for (const bool escape : {false, true})
                {
                    SCOPED_TRACE(static_cast<int>(scheme));
                    SCOPED_TRACE(static_cast<int>(mode));
                    SCOPED_TRACE(static_cast<int>(model));
                    SCOPED_TRACE(escape);
                    constexpr auto rz = RzMode::RelativeVelocity;
                    const double sum_r3 = initial_cell.volume / sphere_volume(1.);
                    const double mean = mode == RadiusMode::VolumeMean ? std::cbrt(sum_r3 / (weights[0] + weights[1]))
                                                                       : sum_r3 / sum_r2;
                    const double speed = hindered_speed(model, mean, alpha, rz);
                    Vessel vessel;
                    const auto before = vessel.stock();
                    const auto raw = populate_algebraic_eqmom_family_drift(*vessel.mesh, vessel.state, liquid(model),
                        drag_options(model, rz), mode, WallPolicy::ZeroNormalAtImpermeableWalls, escape ? cap : "");
                    EXPECT_EQ(raw.size(), vessel.state.cells.size());
                    for (std::size_t c = 0; c < vessel.state.cells.size(); ++c)
                    {
                        const auto layer = vessel.layer(c);
                        const bool blocked = layer == 0 || (!escape && layer == layers - 1);
                        near(raw.at(c).radius, mean, mean);
                        near(raw.at(c).gas_volume_fraction, alpha, alpha);
                        near(raw.at(c).velocity.z, speed, speed, slip_tolerance);
                        EXPECT_TRUE(vessel.state.cells[c].drift_velocity.has_value());
                        const auto drift = vessel.state.cells[c].drift_velocity.value_or(EqmomVector{});
                        near(drift.z, blocked ? 0. : speed, speed, slip_tolerance);
                        near(drift.x, 0., speed);
                        near(drift.y, 0., speed);
                    }

                    // Isolate the cap's two stage-center debits from interior flux at its donor cell.
                    vessel.flux(first_surface, escape ? -speed : 0.);
                    const auto result =
                        vessel.advance(first_surface, .98 * p0, {.scheme = scheme, .use_supplied_drift = true}, escape);
                    EXPECT_EQ(result.advance.euler_stages, 2u);
                    EXPECT_EQ(result.advance.substep_durations_s.size(), 1u);
                    const auto [escaped, work, volume_change] =
                        check_balance(vessel, before, result, first_surface, .98 * p0, escape);
                    EXPECT_LT(work, 0.);
                    EXPECT_GT(volume_change, 0.);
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
                        const double first = dt * speed / depth;
                        const double fraction = .5 * (first + (1. - first) * first / first_surface);
                        const auto expected = atoms({weights[0] * fraction, weights[1] * fraction});
                        check_stock(escaped, expected, expected, slip_tolerance);
                    }
                }
}
} // namespace
} // namespace SimpleFluid::Reacting
