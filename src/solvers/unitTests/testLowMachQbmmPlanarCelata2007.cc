/** Closed prescribed planar ALE with atom-dependent and supplied Celata2007 slip. */
#include "QbmmRestartTestSupport.hh"
#include "geometry/mesh/OrthogonalCartesian3D.hh"
#include "geometry/mesh/OrthogonalCylindrial3D.hh"
#include "geometry/mesh/SemiStructuredXY_Z.hh"
#include "solvers/LowMachQbmmCelata2007Slip.hh"
#include "solvers/ReactingMixtureCoupler.hh"
#include "utils/testing_environment.hh"

#include <Teuchos_CommHelpers.hpp>
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <gtest/gtest.h>
#include <numbers>
#include <numeric>
#include <stdexcept>

namespace
{
using namespace SimpleFluid;
namespace R = Reacting;
namespace IO = Testing::QbmmRestart;
using Flow = R::LowMachMixtureSolver;
using Coupler = R::ReactingMixtureCoupler;
using LO = Flow::Pack::local_ordinal_type;
using Method = R::QbmmModelOptions::FamilyTransport;
using Limiter = R::QbmmModelOptions::LinearSlopeLimiter;
using RadiusMode = R::Celata2007FamilyRadiusMode;
using Phase = R::SpeciesPhase;

const auto environment = testing::AddGlobalTestEnvironment(new utils_test::KokkosEnvironment);
constexpr double pressure0 = 100000., temperature0 = 300., gas_constant = 8.31446261815324;
constexpr double density_l = 998., molar_mass = .03, cv_g = 20., viscosity = .001, tension = .072;
constexpr double sphere = 4. * std::numbers::pi / 3., gravity = 9.81, mass_scale = 1e-8;
constexpr double piston_speed = .015625, dt = .001;
constexpr R::SpeciesId species = 47;
constexpr Flow::Vector acceleration{0., 0., -gravity};
constexpr size_t layers = 4;
constexpr std::array radii{.0008, .0016}, counts_per_volume{4e6, 1e6};

enum class Geometry
{
    Cartesian,
    Cylindrical,
    SemiStructured
};

struct Case
{
    Geometry geometry = Geometry::Cartesian;
    Method method = Method::KineticEuler;
    RadiusMode radius = RadiusMode::VolumeMean;
    Limiter limiter = Limiter::RealizabilityOnly;
    bool forced = false;
    bool capillary = false;
    double wall_speed = piston_speed;
    std::uint64_t law_revision = 1, target_revision = 1;
    double kinetic_cfl = 1.;
    int maximum_kinetic_substeps = 1024;
};

double volume(double radius)
{
    return sphere * radius * radius * radius;
}

double mass(size_t a, bool capillary)
{
    const double p = pressure0 + (capillary ? 2. * tension / radii[a] : 0.);
    return volume(radii[a]) * p * molar_mass / (gas_constant * temperature0);
}

double radius_at(double atom_mass, double p, double temperature, bool capillary)
{
    // The ideal gas and Laplace law reduce to p*r^3 + 2*sigma*r^2 = m*R*T/(M*4*pi/3).
    const double rhs = atom_mass * gas_constant * temperature / (molar_mass * sphere);
    double lo = 0., hi = std::cbrt(rhs / p);
    for (int i = 0; i < 56; ++i)
    {
        const double r = std::midpoint(lo, hi);
        if (r * r * (p * r + (capillary ? 2. * tension : 0.)) < rhs)
            lo = r;
        else
            hi = r;
    }
    return std::midpoint(lo, hi);
}

double terminal_speed(double radius, double gas_density)
{
    // Independent root in speed space for the two Celata drag branches.
    const double eo = 4. * gravity * radius * radius * (density_l - gas_density) / tension;
    const double a = 2. * density_l * radius / viscosity;
    const double deform = 8. * eo / (3. * (eo + 4.));
    const double target = 8. * radius * gravity / 3.;
    double lo = 0., hi = 2.;
    for (int i = 0; i < 56; ++i)
    {
        const double u = std::midpoint(lo, hi);
        const double spherical = 24. * (1. + .15 * std::pow(a * u, .687)) * u / a;
        if (std::max(spherical, deform * u * u) < target)
            lo = u;
        else
            hi = u;
    }
    return std::midpoint(lo, hi);
}

void near(double actual, double expected, double scale)
{
    EXPECT_NEAR(actual, expected, 3e-9 * scale);
}

struct Vessel
{
    Case spec;
    SP<Flow::Mesh> mesh;
    SP<Flow> flow;
    std::unique_ptr<Flow::PlanarMotion> motion;
    std::unique_ptr<Coupler> controller;
    bool reject_node = false, reject_motion = false;
    size_t law_calls = 0, capillary_calls = 0, target_calls = 0, rejected = 0;
    std::optional<R::ReactionLocation> rejected_location;

    explicit Vessel(Case setup = {}) : spec(setup)
    {
        const auto ranks = static_cast<size_t>(Tpetra::getDefaultComm()->getSize());
        if (const auto* expected = std::getenv("SIMPLEFLUID_PLANAR_CELATA_RANKS"))
            EXPECT_EQ(ranks, std::stoul(expected));
        testing::Test::RecordProperty("mpi_ranks", static_cast<int>(ranks));

        const size_t across = ranks % 2 == 0 ? 2 : 1;
        const auto z_partitions = ranks / across;
        ArrReal z;
        for (size_t j = 0; j <= layers; ++j)
            z.push_back(double(j) / layers);
        const Flow::Mesh::DistributionOptions orthogonal{
            .allow_empty_partitions = true, .orthogonal_partitions = std::array<size_t, 3>{across, 1, z_partitions}};
        if (spec.geometry == Geometry::Cartesian)
            mesh = std::make_shared<Flow::Mesh>(
                std::make_shared<Flow::Mesh::Cartesian>(Vec3D<ArrReal>{ArrReal{0., 1.}, ArrReal{0., 1.}, z}),
                orthogonal);
        else if (spec.geometry == Geometry::Cylindrical)
            mesh = std::make_shared<Flow::Mesh>(
                std::make_shared<Flow::Mesh::Cylindrical>(Vec3D<ArrReal>{ArrReal{1., 2.}, ArrReal{-.25, .25}, z}),
                orthogonal);
        else
        {
            using Semi = Meshes::SemiStructuredXY_Z;
            mesh = std::make_shared<Flow::Mesh>(
                std::make_shared<Semi>(Arr<Semi::Vec3>{{0., 0., 0.}, {1., 0., 0.}, {1., 1., 0.}, {0., 1., 0.}},
                    Arr<Arr<unsigned>>{{0, 1, 2, 3}}, z),
                Flow::Mesh::DistributionOptions{
                    .allow_empty_partitions = true, .xy_partitions = across, .z_partitions = z_partitions});
        }
        EXPECT_EQ(sum(int(mesh->num_owned_cells() == 0)), ranks - std::min(layers, z_partitions));
        EXPECT_EQ(sum(mesh->num_owned_cells()), layers);

        const auto catalog = std::make_shared<const R::SpeciesCatalog>(std::vector<R::SpeciesDefinition>{
            {species, "piston material", molar_mass, {{"X", 1}}, {Phase::Liquid, Phase::Dispersed}}});
        constexpr R::ThermodynamicBounds bounds{250., 400., 60000., 150000.};
        const auto liquid = R::make_linear_compressible_mixture_liquid(catalog, bounds,
            [](auto) { return R::LinearCompressibleMixtureLiquid{temperature0, pressure0, density_l, 4000.}; });
        const auto gas = R::make_ideal_gas_mixture(catalog, {{cv_g, temperature0, cv_g * temperature0}}, bounds);
        const auto sigma = std::make_shared<const R::SurfaceTensionLaw>(
            R::make_constant_surface_tension_law(tension, "piston tension"));
        const R::Celata2007QbmmLiquidProperties properties{viscosity, sigma};
        const R::Celata2007SlipOptions celata{acceleration};
        Flow::Options opts;
        opts.minimum_pressure = bounds.minimum_pressure;
        opts.maximum_pressure = bounds.maximum_pressure;
        opts.linear.preconditioner = LinearPreconditioner::None;
        opts.linear.tolerance = 1e-12;
        opts.phase_roles = {{Flow::PhaseRole::BulkLiquid, "carrier"}, {Flow::PhaseRole::DispersedGas, "bubbles"}};
        opts.qbmm_eos_law_identities = {R::ThermalLawIdentity{"piston liquid", 1, catalog->fingerprint()},
            R::ThermalLawIdentity{"piston gas", 1, catalog->fingerprint()}};
        opts.qbmm_model.family_transport = spec.method;
        opts.qbmm_model.capillarity = spec.capillary;
        opts.qbmm_model.kinetic_cfl = spec.kinetic_cfl;
        opts.qbmm_model.maximum_kinetic_substeps = spec.maximum_kinetic_substeps;
        if (spec.capillary)
            opts.qbmm_surface_tension_laws = {nullptr, sigma};
        R::QbmmClosureVersions versions;
        if (kinetic())
        {
            opts.qbmm_model.velocity = R::QbmmModelOptions::Velocity::NodeDependentSlip;
            const auto law = R::make_celata2007_qbmm_node_slip_law(
                catalog, properties, celata, "piston Celata2007", spec.law_revision, spec.forced);
            const auto observed_law = std::make_shared<const R::QbmmNodeSlipLaw>(R::QbmmNodeSlipLaw{law->metadata,
                [this, law](const R::QbmmNodeSlipInput& in)
                {
                    ++law_calls;
                    if (reject_node && in.location && in.location->centroid[2] < .2)
                    {
                        ++rejected;
                        rejected_location = in.location;
                        throw std::domain_error("injected node callback rejection");
                    }
                    const auto speed = law->evaluate(in);
                    check_node(in, speed);
                    return speed;
                },
                law->required_body_acceleration_m_per_s2});
            versions.laws.push_back(observed_law->metadata);
            opts.qbmm_node_slip_laws = {nullptr, observed_law};
        }
        else
        {
            opts.qbmm_model.velocity = R::QbmmModelOptions::Velocity::SuppliedPhaseSlip;
            opts.qbmm_model.linear_slope_limiter = spec.limiter;
        }
        opts.qbmm_families = {nullptr,
            std::make_shared<const R::QbmmPopulationSchema>(catalog, catalog->fingerprint(), "bubbles",
                opts.phase_roles[1], mass_scale, std::vector<R::QbmmMassFraction>{{species, 1.}}, std::move(versions))};
        Flow::State state;
        state.thermodynamic_pressure = pressure0;
        state.qbmm_families = {std::nullopt, Flow::qbmm_family_stamp(*opts.qbmm_families[1])};
        for (size_t c = 0; c < mesh->num_owned_cells(); ++c)
        {
            const auto id = static_cast<LO>(c);
            const double zc = mesh->cell_centroid(id).z, v = mesh->cell_volume(id);
            const double p = pressure0 + (spec.forced ? 970. * gravity * (.5 - zc) : 0.);
            R::QbmmMomentBlock moments{};
            double gas_volume = 0.;
            for (size_t a = 0; a < radii.size(); ++a)
            {
                const double m = mass(a, spec.capillary), r = radius_at(m, p, temperature0, spec.capillary);
                const double n = counts_per_volume[a] * v;
                gas_volume += n * volume(r);
                for (size_t k = 0; k < moments.size(); ++k)
                    moments[k] += n * std::pow(m / mass_scale, k);
            }
            const double gas_moles = moments[1] * mass_scale / molar_mass;
            auto& cell = state.cells.emplace_back();
            cell.velocity.z = spec.wall_speed * zc;
            cell.mechanical_pressure = p - pressure0;
            cell.phases = {{liquid, {(v - gas_volume) * density_l / molar_mass}, p, 0., temperature0},
                {gas, {gas_moles}, p, gas_moles * cv_g * temperature0, temperature0}};
            cell.phase_numbers = {std::nullopt, moments[0]};
            cell.qbmm_shape = {std::nullopt, R::QbmmShapeState{moments[2], moments[3]}};
        }
        if (!kinetic())
        {
            const auto drift = R::populate_celata2007_qbmm_family_drift(*mesh, state, 1, opts, properties, celata,
                spec.radius, R::Celata2007WallPolicy::ZeroNormalAtImpermeableWalls);
            check_family_drift(state, drift);
        }
        flow = std::make_shared<Flow>(mesh, std::vector{liquid, gas}, opts);
        flow->initialize(std::move(state));

        const PlanarALEMeshMotionOptions motion_options{.maximum_level_change = .01};
        if (!spec.forced)
        {
            motion = std::make_unique<Flow::PlanarMotion>(mesh, motion_options);
            return;
        }
        R::ReactingMixtureOptions controls;
        controls.mechanism = std::make_shared<const R::ReactionMechanism>(
            catalog, std::vector<R::ReactionDefinition>{}, gas->energy_convention());
        controls.phases = {{Phase::Liquid, {}, {}}, {Phase::Dispersed, "bubbles", {}}};
        controls.source_identity = "inert Celata2007 piston";
        controls.body_acceleration = acceleration;
        controls.planar_motion = std::make_shared<const R::MixturePlanarMotionProvider>(R::MixturePlanarMotionProvider{
            mesh, motion_options, "Celata2007 piston target", spec.target_revision, [this](double time, double step)
            {
                ++target_calls;
                return reject_motion ? 0. : height(time + step);
            }});
        controller = std::make_unique<Coupler>(flow, controls);
    }

    bool kinetic() const { return spec.method == Method::KineticEuler; }
    double height(double time) const { return 1. + spec.wall_speed * time; }
    double area() const { return spec.geometry == Geometry::Cylindrical ? .75 : 1.; }

    template<class T> T sum(T local) const
    {
        T result{};
        Teuchos::reduceAll(*mesh->owned_cell_map()->getComm(), Teuchos::REDUCE_SUM, 1, &local, &result);
        return result;
    }

    template<size_t n> std::array<double, n> sum(const std::array<double, n>& local) const
    {
        std::array<double, n> result{};
        Teuchos::reduceAll(
            *mesh->owned_cell_map()->getComm(), Teuchos::REDUCE_SUM, int(n), local.data(), result.data());
        return result;
    }

    void check_node(const R::QbmmNodeSlipInput& in, const std::array<double, 3>& speed)
    {
        const double r = radius_at(in.mass_kg_per_bubble, in.absolute_pressure_pa, in.temperature_K, spec.capillary);
        const double density = in.mass_kg_per_bubble / volume(r);
        near(in.diameter_m, 2. * r, r);
        near(speed[2], terminal_speed(r, density), 1.);
        EXPECT_EQ(speed[0], 0.);
        EXPECT_EQ(speed[1], 0.);
        EXPECT_EQ(in.body_acceleration_m_per_s2, spec.forced ? std::optional{acceleration} : std::nullopt);
        EXPECT_EQ(bool(in.capillary_node), spec.capillary);
        if (in.capillary_node)
        {
            ++capillary_calls;
            near(in.capillary_node->density_kg_per_m3, density, density);
            near(in.capillary_node->area_m2, 4. * std::numbers::pi * r * r, in.capillary_node->area_m2);
        }
    }

    void check_family_drift(const Flow::State& state, const std::vector<R::Celata2007SlipEvaluation>& drift) const
    {
        EXPECT_EQ(drift.size(), state.cells.size());
        const double family_volume = counts_per_volume[0] * volume(radii[0]) + counts_per_volume[1] * volume(radii[1]);
        const double total_count = counts_per_volume[0] + counts_per_volume[1];
        const double weighted_area =
            counts_per_volume[0] * radii[0] * radii[0] + counts_per_volume[1] * radii[1] * radii[1];
        const double expected_radius = spec.radius == RadiusMode::VolumeMean
                                           ? std::cbrt(family_volume / (sphere * total_count))
                                           : family_volume / (sphere * weighted_area);
        const double expected_speed =
            terminal_speed(expected_radius, pressure0 * molar_mass / (gas_constant * temperature0));
        int moving = 0;
        for (size_t c = 0; c < std::min(drift.size(), state.cells.size()); ++c)
        {
            const auto z = mesh->cell_centroid(static_cast<LO>(c)).z;
            const bool interior = z > .25 && z < .75;
            near(drift[c].radius, expected_radius, expected_radius);
            near(drift[c].velocity.z, expected_speed, 1.);
            near(state.cells[c].drift_velocity[1].z, interior ? expected_speed : 0., 1.);
            moving += state.cells[c].drift_velocity[1].z > 0.;
        }
        EXPECT_EQ(sum(moving), 2);
    }

    Flow::QbmmReport report() const { return controller ? controller->qbmm_report() : flow->qbmm_report(); }

    std::vector<std::byte> archive() const
    {
        return controller ? controller->serialize_qbmm_restart()
                          : flow->serialize_qbmm_restart(*motion, "Celata2007 piston target", spec.target_revision);
    }

    void restore(std::span<const std::byte> image)
    {
        if (controller)
            controller->restore_qbmm_restart(image);
        else
            flow->restore_qbmm_restart(image, *motion, "Celata2007 piston target", spec.target_revision);
    }

    template<class Check> void step(Check&& check)
    {
        if (controller)
        {
            const auto trial = controller->preview(dt);
            check(trial.state(), trial.transport_snapshot(), trial.owned_phase_transport(),
                controller->qbmm_report(trial), trial.diagnostics().flow);
            controller->commit(trial);
        }
        else
        {
            const auto trial = flow->preview_ale(dt, *motion, height(flow->state().time + dt));
            check(trial.state(), trial.transport_snapshot(), trial.owned_phase_transport(), flow->qbmm_report(trial),
                trial.diagnostics());
            flow->commit_ale(trial, *motion);
        }
    }
};

std::array<double, 7> stocks(const Flow::State& state)
{
    std::array<double, 7> total{};
    for (const auto& c : state.cells)
    {
        total[0] += c.phases[0].moles[0];
        total[1] += c.phases[1].moles[0];
        total[2] += *c.phase_numbers[1];
        total[3] += c.qbmm_shape[1]->H2;
        total[4] += c.qbmm_shape[1]->H3;
        total[5] += c.phases[0].internal_energy + c.phases[1].internal_energy;
        total[6] += molar_mass * (c.phases[0].moles[0] + c.phases[1].moles[0]);
    }
    return total;
}

size_t layer(double z)
{
    return static_cast<size_t>(z * layers);
}

void check_kinetic_faces(
    Vessel& vessel, const Flow::QbmmIntervalReport& interval, std::span<const Flow::PhaseFaceTransport> faces)
{
    // One stage starts on the original geometry. The layer cell averages contain the two prescribed atom weights.
    std::array<double, layers * 2> local_slip{};
    for (const auto& in : interval.local_kinetic_law_receipts)
    {
        const auto& mesh = *vessel.mesh;
        EXPECT_EQ(in.substep, 0);
        EXPECT_DOUBLE_EQ(in.duration, dt);
        EXPECT_EQ(in.phase, 1);
        EXPECT_LT(in.atom, radii.size());
        if (in.atom >= radii.size())
            continue;
        near(in.mass_kg_per_bubble, mass(in.atom, vessel.spec.capillary), mass(in.atom, vessel.spec.capillary));
        for (size_t c = 0; c < mesh.num_owned_cells(); ++c)
        {
            const auto id = static_cast<LO>(c);
            if (mesh.cell_geometry_global_id(id) == in.geometry_cell_id)
                local_slip[2 * layer(mesh.cell_centroid(id).z) + in.atom] = in.slip_velocity.z;
        }
    }
    const auto slip = vessel.sum(local_slip);
    for (size_t j = 0; j < layers; ++j)
    {
        EXPECT_GT(slip[2 * j], 0.);
        EXPECT_GT(slip[2 * j + 1], slip[2 * j]);
    }

    const auto& mesh = *vessel.mesh;
    const auto& flux = vessel.flow->volume_flux();
    int axial_interior = 0, axial_wall = 0, moving = 0;
    for (const auto face : flux.owned_face_ids())
    {
        const auto& receipt = faces[flux.owned_row(face)];
        const auto area_z = mesh.face_area_vector(face).z;
        near(receipt.mesh_volume_flux, vessel.spec.wall_speed * mesh.face_centroid(face).z * area_z, 1e-2);
        const auto& packet = receipt.qbmm_flux.at(1);
        EXPECT_TRUE(packet && packet->kinetic);
        if (!packet || !packet->kinetic)
            continue;
        EXPECT_EQ(receipt.phase_volume_flux[1], 0.);
        EXPECT_EQ(receipt.relative_phase_volume_flux[1], 0.);
        if (mesh.is_geometry_exterior_face(face))
        {
            axial_wall += area_z != 0.;
            EXPECT_EQ(receipt.carrier_volume_flux, receipt.mesh_volume_flux);
            EXPECT_EQ(packet->kinetic->forward.integrated_count, 0.);
            EXPECT_EQ(packet->kinetic->backward.integrated_count, 0.);
            EXPECT_EQ(packet->population_number_flux, 0.);
            EXPECT_EQ(packet->material_volume_flux, 0.);
            continue;
        }
        ++axial_interior;
        const double relative = receipt.carrier_volume_flux - receipt.mesh_volume_flux;
        const auto owner = mesh.owner_cell(face);
        for (bool forward : {true, false})
        {
            const auto donor = forward ? owner : mesh.opposite_or_periodic_neighbor_cell(face, owner);
            const auto j = layer(mesh.cell_centroid(donor).z);
            const auto& direction = forward ? packet->kinetic->forward : packet->kinetic->backward;
            R::QbmmMomentBlock expected{};
            for (size_t a = 0; a < radii.size(); ++a)
            {
                const double rate = relative + area_z * slip[2 * j + a];
                const double count_rate = counts_per_volume[a] * (forward ? std::max(rate, 0.) : std::min(rate, 0.));
                for (size_t k = 0; k < expected.size(); ++k)
                    expected[k] += count_rate * std::pow(mass(a, vessel.spec.capillary) / mass_scale, k);
            }
            for (size_t k = 0; k < expected.size(); ++k)
                near(direction.moment_flux[k], expected[k], std::max(1., std::abs(expected[k])));
            const double packet_mass = expected[1] * mass_scale;
            near(direction.mass_flux, packet_mass, std::max(1e-10, std::abs(packet_mass)));
            near(direction.species_molar_flux[0], packet_mass / molar_mass,
                std::max(1e-8, std::abs(packet_mass / molar_mass)));
            moving += direction.integrated_count != 0.;
        }
    }
    EXPECT_EQ(vessel.sum(axial_interior), layers - 1);
    EXPECT_EQ(vessel.sum(axial_wall), 2);
    EXPECT_GT(vessel.sum(moving), 0);
}

void compare(const Vessel& a, const Vessel& b);

void qualify(Case spec)
{
    Vessel vessel(spec);
    const auto accepted = vessel.flow->state();
    const auto old = vessel.sum(stocks(accepted));
    const auto old_epoch = vessel.mesh->geometry_epoch();
    const auto check = [&](const Flow::State& state, const Flow::TransportSnapshot& transport,
                           std::span<const Flow::PhaseFaceTransport> faces, const Flow::QbmmReport& report,
                           const Flow::Diagnostics& diagnostics)
    {
        if (spec.method != Method::NativeImplicit || spec.forced)
            EXPECT_EQ(vessel.mesh->geometry_epoch(), old_epoch);
        EXPECT_EQ(vessel.flow->state().time, 0.);
        EXPECT_EQ(transport.old_geometry_epoch, old_epoch);
        EXPECT_NE(transport.new_geometry_epoch, old_epoch);
        EXPECT_DOUBLE_EQ(state.time, dt);
        EXPECT_TRUE(report.interval);
        EXPECT_EQ(diagnostics.family_transport, spec.method);
        EXPECT_LE(diagnostics.maximum_continuity_residual,
            std::max(vessel.flow->options().continuity_tolerance,
                8. * vessel.flow->options().linear.tolerance * diagnostics.pressure_linear_rhs_norm_floor));
        const auto now = vessel.sum(stocks(state));
        for (size_t i = 0; i < 5; ++i)
            near(now[i], old[i], old[i]);
        near(now[5] - old[5], diagnostics.pressure_work, std::max(std::abs(now[5]), std::abs(old[5])));
        EXPECT_LT(diagnostics.pressure_work * spec.wall_speed, 0.);
        EXPECT_EQ(diagnostics.body_acceleration_m_per_s2, spec.forced ? std::optional{acceleration} : std::nullopt);
        if (spec.forced)
        {
            EXPECT_TRUE(diagnostics.impulse_parts);
            if (diagnostics.impulse_parts)
            {
                EXPECT_NEAR(diagnostics.impulse_parts->body.z, old[6] * dt * -gravity, 1e-11);
                EXPECT_EQ(diagnostics.impulse_parts->other, Flow::Vector{});
            }
        }
        EXPECT_EQ(report.cells.size(), state.cells.size());
        for (size_t c = 0; c < std::min(report.cells.size(), state.cells.size()); ++c)
        {
            near(transport.old_control_volumes[c], vessel.area() / layers, vessel.area() / layers);
            EXPECT_DOUBLE_EQ(vessel.mesh->cell_volume(static_cast<LO>(c)), transport.old_control_volumes[c]);
            near(transport.new_control_volumes[c], vessel.area() * vessel.height(dt) / layers, vessel.area() / layers);
            near(report.cells[c].bulk_volume_m3, transport.new_control_volumes[c], vessel.area() / layers);
            const auto& family = *report.cells[c].families.at(1);
            EXPECT_EQ(family.capillary.has_value(), spec.capillary);
            EXPECT_EQ(family.quadrature.active_atoms, 2);
            if (family.capillary)
                EXPECT_GT(family.capillary->nodes[0].absolute_pressure_pa, family.capillary->carrier_pressure_pa);
            if (vessel.kinetic())
            {
                EXPECT_TRUE(family.kinetic_closure);
                if (!family.kinetic_closure)
                    continue;
                // End-wall-adjacent cells retain physical terminal slip. Their exterior packets are closed.
                EXPECT_GT(family.kinetic_closure->node_velocities[0].z, 0.);
                EXPECT_GT(family.kinetic_closure->node_velocities[1].z, family.kinetic_closure->node_velocities[0].z);
            }
            else
                EXPECT_EQ(state.cells[c].drift_velocity, accepted.cells[c].drift_velocity);
        }
        if (vessel.kinetic())
        {
            EXPECT_EQ(diagnostics.kinetic_substeps, 1);
            EXPECT_GT(diagnostics.maximum_kinetic_cfl, 0.);
            EXPECT_LE(diagnostics.maximum_kinetic_cfl, vessel.flow->options().qbmm_model.kinetic_cfl);
            EXPECT_EQ(vessel.sum(vessel.capillary_calls) > 0, spec.capillary);
            if (vessel.sum(int(bool(report.interval))) == Tpetra::getDefaultComm()->getSize())
                check_kinetic_faces(vessel, *report.interval, faces);
        }
        else
        {
            if (spec.method == Method::RealizableLinearSSPRK2)
            {
                EXPECT_EQ(report.linear_slope_limiter, spec.limiter);
                EXPECT_GT(diagnostics.linear_substeps, 0);
                EXPECT_EQ(diagnostics.linear_stages, 2u * diagnostics.linear_substeps);
                EXPECT_LE(diagnostics.maximum_linear_cfl, vessel.flow->options().qbmm_model.linear_cfl);
            }
            size_t moving = 0;
            const auto& flux = vessel.flow->volume_flux();
            for (const auto face : flux.owned_face_ids())
            {
                const auto& receipt = faces[flux.owned_row(face)];
                const auto& packet = receipt.qbmm_flux.at(1);
                EXPECT_TRUE(packet);
                if (!packet)
                    continue;
                if (vessel.mesh->is_geometry_exterior_face(face))
                {
                    EXPECT_EQ(receipt.relative_phase_volume_flux[1], 0.);
                    EXPECT_EQ(packet->population_number_flux, 0.);
                }
                else
                    moving += packet->population_number_flux != 0.;
            }
            EXPECT_GT(vessel.sum(moving), 0);
        }
    };
    vessel.step(check);
    EXPECT_DOUBLE_EQ(vessel.flow->state().time, dt);
    EXPECT_NE(vessel.mesh->geometry_epoch(), old_epoch);
    double local = 0.;
    for (size_t c = 0; c < vessel.mesh->num_owned_cells(); ++c)
        local += vessel.mesh->cell_volume(static_cast<LO>(c));
    near(vessel.sum(local), vessel.area() * vessel.height(dt), vessel.area());

    if (!vessel.kinetic())
    {
        Vessel resumed(spec);
        resumed.restore(vessel.archive());
        compare(vessel, resumed);
        const auto no_check = [](const auto&...) {};
        vessel.step(no_check);
        resumed.step(no_check);
        compare(vessel, resumed);
    }
}

void compare(const Vessel& a, const Vessel& b)
{
    const auto& x = a.flow->state();
    const auto& y = b.flow->state();
    EXPECT_EQ(x.time, y.time);
    near(x.thermodynamic_pressure, y.thermodynamic_pressure, pressure0);
    ASSERT_EQ(x.cells.size(), y.cells.size());
    for (size_t c = 0; c < x.cells.size(); ++c)
    {
        const auto& l = x.cells[c];
        const auto& r = y.cells[c];
        const auto id = static_cast<LO>(c);
        near(a.mesh->cell_volume(id), b.mesh->cell_volume(id), b.mesh->cell_volume(id));
        near(l.velocity.z, r.velocity.z, 1.);
        near(l.mechanical_pressure, r.mechanical_pressure, pressure0);
        EXPECT_EQ(l.drift_velocity, r.drift_velocity);
        near(*l.phase_numbers[1], *r.phase_numbers[1], *r.phase_numbers[1]);
        near(l.qbmm_shape[1]->H2, r.qbmm_shape[1]->H2, r.qbmm_shape[1]->H2);
        near(l.qbmm_shape[1]->H3, r.qbmm_shape[1]->H3, r.qbmm_shape[1]->H3);
        for (size_t p = 0; p < l.phases.size(); ++p)
        {
            near(l.phases[p].moles[0], r.phases[p].moles[0], r.phases[p].moles[0]);
            near(l.phases[p].temperature, r.phases[p].temperature, temperature0);
            near(l.phases[p].internal_energy, r.phases[p].internal_energy, std::abs(r.phases[p].internal_energy) + 1.);
        }
    }
    for (const auto face : a.flow->volume_flux().owned_face_ids())
        near(a.flow->volume_flux().owned_value(face), b.flow->volume_flux().owned_value(face), 1.);
}

TEST(LowMachQbmmPlanarCelata2007, KineticCartesianUnforced)
{
    qualify({});
}

TEST(LowMachQbmmPlanarCelata2007, KineticCartesianForcedCapillary)
{
    qualify({.forced = true, .capillary = true});
}

TEST(LowMachQbmmPlanarCelata2007, KineticAxialCylindricalAndSemistructured)
{
    for (const auto geometry : {Geometry::Cylindrical, Geometry::SemiStructured})
        for (bool forced : {false, true})
        {
            SCOPED_TRACE(static_cast<int>(geometry));
            SCOPED_TRACE(forced);
            qualify({.geometry = geometry,
                .forced = forced,
                .capillary = forced,
                .wall_speed = geometry == Geometry::Cylindrical ? -piston_speed : piston_speed});
        }
}

TEST(LowMachQbmmPlanarCelata2007, KineticRollbackAndPortableContinuation)
{
    const auto no_check = [](const auto&...) {};
    for (const Case spec :
        {Case{}, Case{.forced = true}, Case{.capillary = true}, Case{.forced = true, .capillary = true}})
    {
        SCOPED_TRACE(spec.forced);
        SCOPED_TRACE(spec.capillary);
        Vessel original(spec);
        original.step(no_check);
        const auto accepted = original.archive();
        ASSERT_GE(accepted.size(), 24);
        EXPECT_EQ(accepted[8], std::byte{12});
        EXPECT_EQ(accepted[16], static_cast<std::byte>(24 + int(spec.forced) + 2 * int(spec.capillary)));
        const auto epoch = original.mesh->geometry_epoch();
        if (spec.forced && spec.capillary)
        {
            const auto retained = original.controller->preview(dt);
            const auto preview_id = original.controller->qbmm_report(retained).provenance.preview_id;
            const auto law_calls = original.law_calls;
            original.reject_motion = true;
            EXPECT_THROW((void) original.controller->preview(dt), std::exception);
            original.reject_motion = false;
            EXPECT_EQ(original.law_calls, law_calls);
            EXPECT_EQ(original.archive(), accepted);
            original.reject_node = true;
            EXPECT_THROW((void) original.controller->preview(dt), std::exception);
            original.reject_node = false;
            EXPECT_EQ(original.sum(original.rejected), 1);
            if (original.rejected_location)
                EXPECT_NE(original.rejected_location->geometryEpoch, epoch);
            EXPECT_EQ(original.mesh->geometry_epoch(), epoch);
            EXPECT_EQ(original.archive(), accepted);
            EXPECT_EQ(original.controller->qbmm_report(retained).provenance.preview_id, preview_id);
            const auto before_commit = std::array{original.law_calls, original.target_calls};
            original.controller->commit(retained);
            EXPECT_EQ((std::array{original.law_calls, original.target_calls}), before_commit);
        }
        else
            original.step(no_check);

        Vessel resumed(spec);
        const auto before_restore = std::array{resumed.law_calls, resumed.target_calls};
        resumed.restore(accepted);
        EXPECT_EQ((std::array{resumed.law_calls, resumed.target_calls}), before_restore);
        const auto report = resumed.report();
        EXPECT_EQ(report.provenance.origin, Flow::QbmmStateOrigin::PortableRestart);
        EXPECT_FALSE(report.interval);
        EXPECT_EQ(report.kinetic_substeps, 1);
        resumed.step(no_check);
        compare(original, resumed);

        if (spec.forced != spec.capillary)
            continue;

        // Reseal the image with a different previous surface, keeping the
        // duration, accepted surface and stored absolute wall rates intact.
        std::vector<std::byte> wall_interval;
        for (const auto word : {std::uint64_t{1}, std::bit_cast<std::uint64_t>(1.), std::bit_cast<std::uint64_t>(dt)})
            IO::append_restart_word(wall_interval, word);
        auto damaged = accepted;
        damaged.resize(damaged.size() - 16);
        const auto match = std::ranges::search(damaged, wall_interval);
        const bool unique =
            !match.empty() &&
            std::ranges::search(match.end(), damaged.end(), wall_interval.begin(), wall_interval.end()).empty();
        EXPECT_TRUE(unique);
        ASSERT_EQ(original.sum(int(unique)), Tpetra::getDefaultComm()->getSize());
        std::vector<std::byte> changed_surface;
        IO::append_restart_word(changed_surface, std::bit_cast<std::uint64_t>(1. + .5 * piston_speed * dt));
        std::ranges::copy(changed_surface, match.begin() + 8);
        IO::append_restart_checksums(*original.mesh->owned_cell_map()->getComm(), damaged);
        const auto before_damage = original.archive();
        const auto accepted_epoch = original.mesh->geometry_epoch();
        const auto callbacks = std::array{original.law_calls, original.target_calls};
        int wall_rejections = 0;
        try
        {
            original.restore(damaged);
            ADD_FAILURE() << "Restored a wall interval inconsistent with the accepted absolute flux";
        }
        catch (const std::exception& error)
        {
            wall_rejections = std::string_view(error.what()).find("differs from the accepted planar wall sweep") !=
                              std::string_view::npos;
        }
        EXPECT_EQ(original.sum(wall_rejections), 1);
        EXPECT_EQ(original.archive(), before_damage);
        EXPECT_EQ(original.mesh->geometry_epoch(), accepted_epoch);
        EXPECT_EQ((std::array{original.law_calls, original.target_calls}), callbacks);

        std::array incompatible_cases{spec, spec, spec, spec, spec};
        incompatible_cases[0].law_revision = 2;
        incompatible_cases[1].target_revision = 2;
        incompatible_cases[2].capillary = !spec.capillary;
        incompatible_cases[3].kinetic_cfl = .5;
        incompatible_cases[4].maximum_kinetic_substeps = 64;
        for (const auto& incompatible : incompatible_cases)
        {
            Vessel wrong(incompatible);
            const auto before = wrong.archive();
            const auto before_epoch = wrong.mesh->geometry_epoch();
            const auto callbacks = std::array{wrong.law_calls, wrong.target_calls};
            EXPECT_THROW(wrong.restore(accepted), std::exception);
            EXPECT_EQ(wrong.archive(), before);
            EXPECT_EQ(wrong.mesh->geometry_epoch(), before_epoch);
            EXPECT_EQ((std::array{wrong.law_calls, wrong.target_calls}), callbacks);
        }
    }

    Vessel exhausted({.kinetic_cfl = 1e-5, .maximum_kinetic_substeps = 1});
    const auto before = exhausted.archive();
    const auto epoch = exhausted.mesh->geometry_epoch();
    try
    {
        exhausted.step(no_check);
        ADD_FAILURE() << "Accepted a kinetic interval beyond the subcycle cap";
    }
    catch (const std::exception& error)
    {
        EXPECT_NE(std::string_view(error.what()).find("exhausted its subcycle cap"), std::string_view::npos);
    }
    EXPECT_EQ(exhausted.mesh->geometry_epoch(), epoch);
    EXPECT_FALSE(exhausted.motion->has_active_trial());
    EXPECT_EQ(exhausted.archive(), before);
}

TEST(LowMachQbmmPlanarCelata2007, SuppliedFamilyModes)
{
    for (const auto method : {Method::NativeImplicit, Method::RealizableLinearSSPRK2})
        for (const auto radius : {RadiusMode::VolumeMean, RadiusMode::SauterMean})
        {
            SCOPED_TRACE(static_cast<int>(method));
            SCOPED_TRACE(static_cast<int>(radius));
            qualify({.method = method,
                .radius = radius,
                .limiter = method == Method::RealizableLinearSSPRK2 && radius == RadiusMode::SauterMean
                               ? Limiter::TvdMc
                               : Limiter::RealizabilityOnly});
        }
}
} // namespace
