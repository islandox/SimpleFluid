/** @file testLowMachFaceTransportAdapter.cc
 * Focused canonical-face conservation, receipt and collective failure contracts.
 */
#include "equations/CollectiveValidation.hh"
#include "geometry/AnnularSemiStructuredMeshFactory.hh"
#include "geometry/PlanarALEMeshMotion.hh"
#include "geometry/mesh/OrthogonalCartesian3D.hh"
#include "geometry/unitTests/region_mesh_helpers.hh"
#include "solvers/details/LowMachFaceSourceComposition.hh"
#include "solvers/details/LowMachFaceTransportAdapter.hh"
#include "solvers/details/LowMachFourierThermal.hh"
#include "solvers/unitTests/LowMachEqmomNativeFixtures.hh"
#include "utils/testing_environment.hh"
#include <Teuchos_CommHelpers.hpp>
#include <algorithm>
#include <cmath>
#include <gtest/gtest.h>
#include <limits>
#include <set>

namespace
{
namespace S = SimpleFluid;
namespace R = S::Reacting;
namespace F = R::low_mach_faces;
using Flow = F::Flow;
using LO = F::LO;
constexpr R::SpeciesId solvent = 9, one = 14, two = 29;
testing::Environment* const environment = testing::AddGlobalTestEnvironment(new utils_test::KokkosEnvironment);

struct Fixture
{
    std::shared_ptr<Flow::Mesh> mesh;
    std::shared_ptr<const R::SpeciesCatalog> catalog;
    std::shared_ptr<const R::MixtureThermodynamics> liquid;
    Flow::TransportSnapshot transport;
    Flow::State thermal;
    std::vector<R::CellSpeciesState> accepted, post_chemistry;
    std::vector<std::vector<std::array<long double, 2>>> post_source_parts;
    std::vector<R::SpeciesSourceLedger> chemistry_ledgers;
    R::SpeciesId finite_counter;
    explicit Fixture(std::size_t count = 2, R::SpeciesId counter_id = solvent, double composition_capacity_slope = 0,
        std::shared_ptr<Flow::Mesh> provided_mesh = {})
        : mesh(std::move(provided_mesh)), finite_counter(counter_id)
    {
        if (!mesh)
        {
            S::ArrReal z;
            for (std::size_t c = 0; c <= count; ++c)
                z.push_back(double(c) / count);
            Flow::Mesh::DistributionOptions distribution;
            distribution.allow_empty_partitions = true;
            mesh = std::make_shared<Flow::Mesh>(std::make_shared<S::Meshes::OrthogonalCartesian3D>(
                                                    S::Vec3D<S::ArrReal>{S::ArrReal{0, 1}, S::ArrReal{0, 1}, z}),
                distribution);
        }
        catalog = std::make_shared<const R::SpeciesCatalog>(
            std::vector<R::SpeciesDefinition>{{finite_counter, "explicit finite counter", .010, {{"X", 1}},
                                                  {R::SpeciesPhase::Liquid, R::SpeciesPhase::Resolved}},
                {one, "dissolved first molecule", .020, {{"X", 2}}, {R::SpeciesPhase::Dissolved}},
                {two, "dissolved second molecule", .040, {{"X", 4}}, {R::SpeciesPhase::Dissolved}}},
            7);
        liquid = R::make_linear_compressible_mixture_liquid(
            catalog, {250, 600, 10000, 2000000},
            [composition_capacity_slope](std::span<const double> x)
            {
                return R::LinearCompressibleMixtureLiquid{
                    300, 100000, 1000, 4200 + composition_capacity_slope * x[1], 0, 1e-9, 0, 0, 0};
            },
            R::EnergyConvention::SensibleEnergy);
        transport.accepted_revision = thermal.revision = 3;
        transport.accepted_generation = 7;
        transport.schema_fingerprint = catalog->fingerprint();
        transport.old_geometry_epoch = transport.new_geometry_epoch = mesh->geometry_epoch();
        transport.time_step = .125;
        transport.stage = {"manufactured-root-source-stage", 1, 19, 0};
        thermal.thermodynamic_pressure = 100000;
        const R::ReactionMechanism chemistry(
            catalog, {{82, "finite first molecule becomes half a second molecule",
                         {{one, R::SpeciesPhase::Dissolved, -1, {}}, {two, R::SpeciesPhase::Dissolved, .5, {}}}, 0.}});
        for (std::size_t c = 0; c < mesh->num_owned_cells(); ++c)
        {
            const auto cell = static_cast<LO>(c);
            const double v = mesh->cell_volume(cell);
            const auto gid = mesh->cell_global_id(cell);
            const double a = count == 2 ? (gid == 0 ? 2. : 0.) : (gid == 1 ? 1. : 0.);
            const double b = count == 2 ? (gid == 0 ? 0. : 1.) : 0.;
            R::CellSpeciesState state(*catalog);
            state.set_amount(*catalog, one, R::SpeciesPhase::Dissolved, a * v);
            state.set_amount(*catalog, two, R::SpeciesPhase::Dissolved, b * v);
            state.set_amount(
                *catalog, finite_counter, R::SpeciesPhase::Liquid, (1000 * v - .020 * a * v - .040 * b * v) / .010);
            accepted.push_back(state);
            R::ReactionSourceInput input;
            if (count == 2 && gid == 0)
                input.integratedExtents = {{82, .25 * v}};
            const auto produced =
                R::advance_reactions(chemistry, state, {0, 300, 100000, v, v}, transport.time_step, input);
            post_chemistry.push_back(produced.state); // Actual pure chemistry is the finite donor base.
            post_source_parts.push_back(produced.localReceipt.postSourceAmounts);
            chemistry_ledgers.push_back(produced.ledger);
            const double temperature = count == 2 && gid == 1 ? 400. : 300.;
            std::vector<double> moles{state.amount(*catalog, finite_counter, R::SpeciesPhase::Liquid),
                state.amount(*catalog, one, R::SpeciesPhase::Dissolved),
                state.amount(*catalog, two, R::SpeciesPhase::Dissolved)};
            std::vector<double> x(moles);
            double total = 0;
            for (const auto n : x)
                total += n;
            for (auto& fraction : x)
                fraction /= total;
            const double u = 1000 * v * liquid->evaluate(temperature, 100000, x).internal_energy;
            Flow::CellState candidate;
            candidate.phases = {{liquid, moles, 100000, u, temperature}};
            candidate.velocity = Flow::Vector{gid == 0 ? 3. : -2., 0., 0.};
            thermal.cells.push_back(candidate);
            // Deliberately unrelated numerical work volume: it must never be used as a concentration denominator.
            transport.cells.push_back({{{moles, u, 99. * v, std::nullopt}}});
            transport.old_control_volumes.push_back(v);
            transport.new_control_volumes.push_back(v);
        }
    }
    Flow::SourceStageContext context() const { return {transport, thermal, *mesh}; }
    F::PhaseBindings bindings() const
    {
        return {{{R::SpeciesPhase::Liquid, {}}, {R::SpeciesPhase::Dissolved, {}}, {R::SpeciesPhase::Dissolved, {}}}};
    }
    void prepare_ordered_chemistry(F::LocalChemistryStage& prepared, std::size_t phase_count) const
    {
        prepared.post_chemistry = post_chemistry;
        prepared.post_chemistry_parts = post_source_parts;
        prepared.ledgers = chemistry_ledgers;
        prepared.caloric_guesses = thermal.cells;
        prepared.gross_events.resize(thermal.cells.size());
        prepared.sums.reset(thermal.cells.size(), phase_count, catalog->species().size());
        for (std::size_t c = 0; c < thermal.cells.size(); ++c)
        {
            for (std::size_t s = 0; s < catalog->species().size(); ++s)
                prepared.sums.add_material(c, 0, s,
                    chemistry_ledgers[c].chemicalChange.amount(*catalog, catalog->species()[s].id,
                        s == 0 ? R::SpeciesPhase::Liquid : R::SpeciesPhase::Dissolved));
            prepared.gross_events[c] = {
                chemistry_ledgers[c].forwardReactionExtents[0], chemistry_ledgers[c].reverseReactionExtents[0]};
        }
    }
    F::Options options(bool heat = true) const
    {
        F::Options result;
        result.identity = "explicit same-liquid face contacts";
        result.schema_fingerprint = catalog->fingerprint();
        F::DiffusionLaw law;
        law.binding.identity = "two finite solutes with supplied solvent counter";
        law.binding.schemaFingerprint = catalog->fingerprint();
        law.binding.counterSpecies = finite_counter;
        law.binding.energyConvention = R::EnergyConvention::SensibleEnergy;
        law.primary_species = {one, two};
        law.molar_conductance = [](const F::FaceContext&) { return std::vector<double>{0., .125, .125}; };
        law.partial_molar_enthalpy = [](R::SpeciesId id, const auto&, const F::SideSample& side)
        {
            const double molar_mass = id == one ? .020 : id == two ? .040 : .010;
            return molar_mass * (100. + 4200. * (side.temperature - 300.));
        };
        result.diffusion = std::move(law);
        if (heat)
            result.fourier = F::FourierLaw{"explicit liquid contact, G=2 W/K", 1, catalog->fingerprint(),
                [](const F::FaceContext&) { return 2.; }};
        return result;
    }
    double sum(double local) const
    {
        double global = 0;
        Teuchos::reduceAll(*mesh->owned_cell_map()->getComm(), Teuchos::REDUCE_SUM, 1, &local, &global);
        return global;
    }
};

F::Options molecular_contact(const Fixture& f, double conductivity)
{
    auto options = f.options();
    options.diffusion.reset();
    options.fourier->identity = "constant effective contact conductivity";
    options.fourier->conductance = [conductivity](const F::FaceContext& face)
    { return conductivity * face.area / face.center_distance; };
    return options;
}

std::shared_ptr<Flow::Mesh> three_skew_prisms()
{
    using Mesh = Flow::Mesh;
    const auto prisms = std::make_shared<Mesh::SemiStructured>(
        S::Arr<Mesh::Vec3>{{0., 0., 0.}, {3., 0., 0.}, {0., 2., 0.}, {.75, .75, 0.}},
        S::Arr<S::Arr<unsigned>>{{0, 1, 3}, {1, 2, 3}, {2, 0, 3}}, S::ArrReal{0., 1.});
    const auto composite = std::make_shared<Mesh::MultiRegion>(
        std::vector<Mesh::MultiRegion::Region>{S::Meshes::native_region("skew_prisms", prisms)},
        std::vector<Mesh::MultiRegion::Interface>{});
    Mesh::DistributionOptions distribution;
    distribution.allow_empty_partitions = true;
    return std::make_shared<Mesh>(composite, distribution);
}

TEST(LowMachFaceTransportTest, ActualPostChemistryEOSDonorsGiveAnalyticTwoSoluteAndHeatPackets)
{
    Fixture f;
    F::LowMachFaceTransportAdapter adapter(f.mesh, f.catalog, f.options(), f.bindings());
    const auto accepted = f.accepted, donor = f.post_chemistry;
    const auto receipt = adapter.preview(f.context(), donor);
    double event_owners = 0, energy = 0;
    for (const auto& event : receipt.diffusion.faces)
    {
        event_owners += event.owner.has_value();
        ASSERT_EQ(event.moles.size(), 3U);
        EXPECT_NEAR(event.moles[1], .02734375, 2e-15); // .125 s*.125 m3/s*(1.75-0) mol/m3.
        EXPECT_NEAR(event.moles[2], -.013671875, 2e-15);
        EXPECT_NEAR(event.counterMoles, 0., 2e-14);
        EXPECT_NEAR(event.enthalpy, -229.6875, 1e-10); // Supplied EOS-consistent donor h: 2 and 16804 J/mol.
        EXPECT_EQ(event.momentum, (std::array<double, 3>{}));
    }
    EXPECT_DOUBLE_EQ(f.sum(event_owners), 1.); // No duplicated global face event on the incident rank.
    for (std::size_t c = 0; c < donor.size(); ++c)
    {
        const bool lower = f.mesh->cell_global_id(static_cast<LO>(c)) == 0;
        const auto& source = receipt.rounded.sources[c];
        EXPECT_NEAR(source.species_moles[0][1], lower ? -.02734375 : .02734375, 2e-15);
        EXPECT_NEAR(source.species_moles[0][2], lower ? .013671875 : -.013671875, 2e-15);
        EXPECT_NEAR(source.species_moles[0][0], 0., 2e-14);
        EXPECT_NEAR(source.internal_energy[0], lower ? 254.6875 : -254.6875, 1e-10);
        for (std::size_t a = 0; a < 3; ++a)
            EXPECT_DOUBLE_EQ(source.momentum.component(a), 0.);
        energy += source.internal_energy[0];
        // One physical phase has constant mass and cp; independent local recovery oracle.
        auto phase = f.thermal.cells[c].phases[0];
        phase.moles = {donor[c].amount(*f.catalog, solvent, R::SpeciesPhase::Liquid),
            donor[c].amount(*f.catalog, one, R::SpeciesPhase::Dissolved),
            donor[c].amount(*f.catalog, two, R::SpeciesPhase::Dissolved)};
        for (std::size_t s = 0; s < phase.moles.size(); ++s)
            phase.moles[s] += source.species_moles[0][s];
        phase.internal_energy += source.internal_energy[0];
        const auto recovered = R::recover_phase_temperatures(std::span{&phase, 1}, phase.internal_energy);
        const double mass = 1000. * f.mesh->cell_volume(static_cast<LO>(c));
        EXPECT_NEAR(recovered.phases[0].temperature,
            f.thermal.cells[c].phases[0].temperature + source.internal_energy[0] / (mass * 4200.), 2e-8);
    }
    EXPECT_DOUBLE_EQ(f.sum(energy), 0.);
    EXPECT_EQ(f.accepted.size(), accepted.size());
    for (std::size_t c = 0; c < donor.size(); ++c)
    {
        EXPECT_EQ(f.accepted[c].amounts, accepted[c].amounts);
        EXPECT_EQ(f.post_chemistry[c].amounts, donor[c].amounts);
    }
    EXPECT_EQ(f.sum(f.mesh->num_owned_cells() == 0 ? 1. : 0.),
        std::max(0, f.mesh->owned_cell_map()->getComm()->getSize() - 2));
}

TEST(LowMachFaceTransportTest, AllIncidentFaceDemandsReserveOneFiniteDonorBeforeAnyCredit)
{
    Fixture f(3);
    auto options = f.options(false);
    options.diffusion->molar_conductance = [](const auto&) { return std::vector<double>{0., 1.6, 0.}; };
    // Center owns 1/3 mol; either demand .2 mol is admissible, both together are not.
    F::LowMachFaceTransportAdapter both(f.mesh, f.catalog, options, f.bindings());
    EXPECT_ANY_THROW((void) both.preview(f.context(), f.post_chemistry));
    options.identity = "one selected physical face";
    options.diffusion->molar_conductance = [](const F::FaceContext& face)
    { return std::vector<double>{0., face.owner.concentrations[1] < face.neighbor.concentrations[1] ? 1.6 : 0., 0.}; };
    F::LowMachFaceTransportAdapter single(f.mesh, f.catalog, options, f.bindings());
    EXPECT_NO_THROW((void) single.preview(f.context(), f.post_chemistry));
    for (std::size_t c = 0; c < f.post_chemistry.size(); ++c)
        EXPECT_EQ(f.post_chemistry[c].amounts, f.accepted[c].amounts);
}

TEST(LowMachFaceTransportTest, FiniteCounterCannotBorrowAnIncomingSoluteCredit)
{
    Fixture f;
    for (std::size_t c = 0; c < f.post_chemistry.size(); ++c)
        if (f.mesh->cell_global_id(static_cast<LO>(c)) == 1)
            f.post_chemistry[c].set_amount(*f.catalog, solvent, R::SpeciesPhase::Liquid, 0.);
    auto options = f.options(false);
    options.diffusion->primary_species = {one};
    options.diffusion->molar_conductance = [](const auto&) { return std::vector<double>{0., .125, 0.}; };
    F::LowMachFaceTransportAdapter adapter(f.mesh, f.catalog, options, f.bindings());
    EXPECT_ANY_THROW((void) adapter.preview(f.context(), f.post_chemistry));
    for (std::size_t c = 0; c < f.post_chemistry.size(); ++c)
        if (f.mesh->cell_global_id(static_cast<LO>(c)) == 1)
            EXPECT_DOUBLE_EQ(f.post_chemistry[c].amount(*f.catalog, solvent, R::SpeciesPhase::Liquid), 0.);
}

TEST(LowMachFaceTransportTest, OwnerOnlyCoefficientFailureFencesBeforeFaceImportAndValidReplayIsPure)
{
    Fixture f;
    auto invalid = f.options();
    invalid.diffusion->molar_conductance = [](const auto&)
    { return std::vector<double>{0., std::numeric_limits<double>::quiet_NaN(), 0.}; };
    F::LowMachFaceTransportAdapter broken(f.mesh, f.catalog, invalid, f.bindings());
    EXPECT_ANY_THROW((void) broken.preview(f.context(), f.post_chemistry));
    F::LowMachFaceTransportAdapter valid(f.mesh, f.catalog, f.options(), f.bindings());
    const auto first = valid.preview(f.context(), f.post_chemistry);
    const auto second = valid.preview(f.context(), f.post_chemistry);
    EXPECT_EQ(first.stamp, second.stamp);
    for (std::size_t c = 0; c < first.rounded.sources.size(); ++c)
    {
        EXPECT_EQ(first.rounded.sources[c].species_moles, second.rounded.sources[c].species_moles);
        EXPECT_EQ(first.rounded.sources[c].internal_energy, second.rounded.sources[c].internal_energy);
        EXPECT_EQ(first.rounded.gross_events[c], second.rounded.gross_events[c]);
    }
    f.transport.stage.invocation++;
    EXPECT_ANY_THROW(valid.validate_receipt(first, f.context()));
}

TEST(LowMachFaceTransportTest, AsymmetricImmutableMetadataRejectsEvenWhenOnlyAnEmptyRankChangesIt)
{
    Fixture f;
    const auto comm = f.mesh->owned_cell_map()->getComm();
    if (comm->getSize() == 1)
        GTEST_SKIP() << "Requires actual MPI configuration disagreement.";
    auto invalid = f.options();
    if (comm->getRank() == comm->getSize() - 1)
        invalid.revision++;
    EXPECT_ANY_THROW((void) F::LowMachFaceTransportAdapter(f.mesh, f.catalog, invalid, f.bindings()));

    // Same boxes and law, different numbers of collective gradient exchanges.
    using Composite = Flow::Mesh::MultiRegion;
    const auto region = S::Meshes::cartesian_region("column", {{{0., 1.}, {0., 1.}, {0., .5, 1.}}});
    const auto composite = std::make_shared<Flow::Mesh>(
        std::make_shared<Composite>(std::vector<Composite::Region>{region}, std::vector<Composite::Interface>{}),
        Flow::Mesh::DistributionOptions{.allow_empty_partitions = true});
    const auto& selected = comm->getRank() == comm->getSize() - 1 ? composite : f.mesh;
    EXPECT_ANY_THROW(
        (void) F::LowMachFaceTransportAdapter(selected, f.catalog, molecular_contact(f, 1.), f.bindings()));
    EXPECT_NO_THROW((void) F::LowMachFaceTransportAdapter(f.mesh, f.catalog, f.options(), f.bindings()));
}

TEST(LowMachFaceTransportTest, CandidateALEBulkVolumeNeverReplacesEOSVolumeAndStaleReceiptsReject)
{
    Fixture f;
    F::LowMachFaceTransportAdapter adapter(f.mesh, f.catalog, f.options(), f.bindings());
    const auto fixed = adapter.preview(f.context(), f.post_chemistry);
    S::PlanarALEMeshMotion<Flow::Pack> motion(f.mesh);
    motion.begin_trial(1.2, f.transport.time_step);
    f.transport.new_geometry_epoch = f.mesh->geometry_epoch();
    for (std::size_t c = 0; c < f.mesh->num_owned_cells(); ++c)
        f.transport.new_control_volumes[c] = f.mesh->cell_volume(static_cast<LO>(c));
    const auto moved = adapter.preview(f.context(), f.post_chemistry);
    for (std::size_t c = 0; c < moved.rounded.sources.size(); ++c)
    {
        EXPECT_EQ(moved.rounded.sources[c].species_moles, fixed.rounded.sources[c].species_moles);
        EXPECT_EQ(moved.rounded.sources[c].internal_energy, fixed.rounded.sources[c].internal_energy);
    }
    motion.rollback_trial();
    EXPECT_ANY_THROW(adapter.validate_receipt(moved, f.context()));
    f.transport.old_geometry_epoch = f.transport.new_geometry_epoch = f.mesh->geometry_epoch();
    for (std::size_t c = 0; c < f.mesh->num_owned_cells(); ++c)
        f.transport.new_control_volumes[c] = f.mesh->cell_volume(static_cast<LO>(c));
    const auto replay = adapter.preview(f.context(), f.post_chemistry);
    for (std::size_t c = 0; c < replay.rounded.sources.size(); ++c)
        EXPECT_EQ(replay.rounded.sources[c].internal_energy, fixed.rounded.sources[c].internal_energy);
}

TEST(LowMachFaceTransportTest, OwningThermalRecoveryRejectsUnreachableFourierEnergyWithoutPublishing)
{
    Fixture f;
    auto controls = f.options();
    controls.diffusion.reset();
    controls.fourier->conductance = [](const auto&) { return 1e14; };
    F::LowMachFaceTransportAdapter adapter(f.mesh, f.catalog, controls, f.bindings());
    const auto receipt = adapter.preview(f.context(), f.post_chemistry);
    // A finite face packet is not acceptance. The owning solver still enforces caloric/temperature bounds.
    EXPECT_ANY_THROW(S::collective_detail::collective_local_validation(*f.mesh, "Manufactured phase energy gate",
        [&]
        {
            for (std::size_t c = 0; c < f.thermal.cells.size(); ++c)
            {
                auto phase = f.thermal.cells[c].phases[0];
                phase.internal_energy += receipt.rounded.sources[c].internal_energy[0];
                (void) R::recover_phase_temperatures(std::span{&phase, 1}, phase.internal_energy);
            }
        }));
    for (std::size_t c = 0; c < f.thermal.cells.size(); ++c)
        EXPECT_DOUBLE_EQ(
            f.thermal.cells[c].phases[0].temperature, f.mesh->cell_global_id(static_cast<LO>(c)) == 1 ? 400. : 300.);
}

TEST(LowMachFaceTransportTest, RawChemistryAndFourierChannelsComposeBeforeRoundingAndRecoverTwoJoules)
{
    Fixture f;
    auto controls = f.options();
    controls.diffusion.reset();
    controls.fourier->conductance = [](const auto&) { return 8e16; }; // Q=-1e18 J owner->neighbor.
    F::LowMachFaceTransportAdapter adapter(f.mesh, f.catalog, controls, f.bindings());
    const auto result = F::compose_post_chemistry_faces(f.context(), *f.catalog, adapter,
        [&](const Flow::SourceStageContext& context, F::LocalChemistryStage& stage)
        {
            stage.sums.reset(context.mesh.num_owned_cells(), 1, 3);
            stage.caloric_guesses = context.thermodynamic_trial.cells;
            stage.gross_events.resize(context.mesh.num_owned_cells(), std::vector<double>(6));
            const R::ReactionMechanism mechanism(f.catalog,
                {{82, "actual finite chemistry before heat contact",
                    {{one, R::SpeciesPhase::Dissolved, -1, {}}, {two, R::SpeciesPhase::Dissolved, .5, {}}}, 0.}});
            for (std::size_t c = 0; c < context.mesh.num_owned_cells(); ++c)
            {
                const auto cell = static_cast<LO>(c);
                const bool lower = context.mesh.cell_global_id(cell) == 0;
                const double bulk = context.transport.new_control_volumes[c];
                R::CellSpeciesState initial(*f.catalog);
                const auto& transported = context.transport.cells[c].phases[0].moles;
                initial.set_amount(*f.catalog, solvent, R::SpeciesPhase::Liquid, transported[0]);
                initial.set_amount(*f.catalog, one, R::SpeciesPhase::Dissolved, transported[1]);
                initial.set_amount(*f.catalog, two, R::SpeciesPhase::Dissolved, transported[2]);
                std::vector<double> x(transported);
                double total = 0, mass = 0;
                for (std::size_t s = 0; s < x.size(); ++s)
                {
                    total += x[s];
                    mass += x[s] * f.catalog->species()[s].molarMass;
                }
                for (auto& value : x)
                    value = double(value / total);
                const auto& guess = context.thermodynamic_trial.cells[c].phases[0];
                const double phase_volume =
                    double(mass / f.liquid->evaluate(guess.temperature, guess.absolute_pressure, x).density);
                R::ReactionSourceInput input;
                if (lower)
                    input.integratedExtents = {{82, .25 * bulk}};
                input.heat.integratedEnergy = 1.;
                input.externalTransfers = {{"opposed-external-reservoir", solvent, R::SpeciesPhase::Liquid, 0., 0.,
                    lower ? -1e18 : 1e18, {}, {}}};
                const R::ReactionEnvironment environment{context.transport.accepted_time, guess.temperature,
                    guess.absolute_pressure, phase_volume, bulk, R::ReactionVolumeClosure::ThermodynamicPredictor};
                const auto chemistry =
                    R::advance_reactions(mechanism, initial, environment, context.transport.time_step, input);
                stage.post_chemistry.push_back(chemistry.state);
                stage.post_chemistry_parts.push_back(chemistry.localReceipt.postSourceAmounts);
                stage.ledgers.push_back(chemistry.ledger);
                for (std::size_t s = 0; s < 3; ++s)
                {
                    const auto phase = s == 0 ? R::SpeciesPhase::Liquid : R::SpeciesPhase::Dissolved;
                    stage.sums.add_material(
                        c, 0, s, chemistry.ledger.chemicalChange.amount(*f.catalog, f.catalog->species()[s].id, phase));
                }
                // Independent channels stay in ONE accumulator through the later face import/stage.
                stage.sums.add_energy(c, 0, chemistry.ledger.externalHeat);
                stage.sums.add_energy(c, 0, chemistry.ledger.reactionHeat);
                for (const auto& transfer : chemistry.ledger.externalTransfers)
                    stage.sums.add_energy(c, 0, transfer.energy);
                stage.gross_events[c] = {lower ? .25 * bulk : 0., 0., lower ? 0. : 1e18, lower ? 1e18 : 0., 1., 0.};
            }
        });
    double energy = 0;
    for (std::size_t c = 0; c < result.result.sources.size(); ++c)
    {
        EXPECT_DOUBLE_EQ(result.result.sources[c].internal_energy[0], 1.);
        EXPECT_EQ(result.result.gross_events[c].size(), 18U);
        EXPECT_TRUE(std::ranges::any_of(result.result.gross_events[c], [](double amount) { return amount == 1e18; }));
        energy += result.result.sources[c].internal_energy[0];
        auto phase = f.thermal.cells[c].phases[0];
        for (std::size_t s = 0; s < phase.moles.size(); ++s)
            phase.moles[s] += result.result.sources[c].species_moles[0][s];
        phase.internal_energy += result.result.sources[c].internal_energy[0];
        const auto recovered = R::recover_phase_temperatures(std::span{&phase, 1}, phase.internal_energy);
        EXPECT_NEAR(recovered.phases[0].temperature,
            f.thermal.cells[c].phases[0].temperature + 1. / (1000. * f.mesh->cell_volume(static_cast<LO>(c)) * 4200.),
            2e-8);
    }
    EXPECT_DOUBLE_EQ(f.sum(energy), 2.);
    ASSERT_EQ(result.faces.size(), 1U);
    EXPECT_EQ(result.faces.front()->stamp.provider, f.transport.stage);
}

TEST(LowMachFaceTransportTest, IntegratedFaceFluxScalesWithTimeExactlyOnce)
{
    Fixture f;
    auto controls = f.options(false);
    F::LowMachFaceTransportAdapter adapter(f.mesh, f.catalog, controls, f.bindings());
    const auto first = adapter.preview(f.context(), f.post_chemistry);
    f.transport.time_step *= .5;
    f.transport.stage.invocation++;
    const auto half = adapter.preview(f.context(), f.post_chemistry);
    for (std::size_t c = 0; c < first.rounded.sources.size(); ++c)
    {
        for (std::size_t s = 0; s < 3; ++s)
            EXPECT_NEAR(
                half.rounded.sources[c].species_moles[0][s], .5 * first.rounded.sources[c].species_moles[0][s], 2e-15);
        EXPECT_NEAR(
            half.rounded.sources[c].internal_energy[0], .5 * first.rounded.sources[c].internal_energy[0], 1e-10);
    }
    EXPECT_ANY_THROW(adapter.validate_receipt(first, f.context()));
}

TEST(LowMachFaceTransportTest, FourierInversionResolutionDistinguishesJitterFromResolvedHeat)
{
    Fixture f;
    auto controls = f.options();
    controls.diffusion.reset();
    F::LowMachFaceTransportAdapter adapter(f.mesh, f.catalog, std::move(controls), f.bindings());
    constexpr double base = 300., integrated_conductance = .125 * 2., thermal_tolerance = 1e-8;
    const double ulp = std::nextafter(base, 301.) - base;
    const double root_radius = .5 * std::numeric_limits<double>::epsilon() * base;
    const std::vector<std::vector<double>> resolution(f.thermal.cells.size(), {root_radius});
    const auto evaluate = [&](double difference, bool include_resolution)
    {
        for (std::size_t c = 0; c < f.thermal.cells.size(); ++c)
        {
            const bool lower = f.mesh->cell_centroid(static_cast<LO>(c)).z < .5;
            f.thermal.cells[c].phases[0].temperature = base + (lower ? difference : 0.);
        }
        auto context = f.context();
        if (include_resolution)
            context.conditioned_temperature_resolution_K = resolution;
        return adapter.preview(context, f.post_chemistry);
    };
    const auto compare = [&](const F::Receipt& now, const F::Receipt& previous, double tolerance)
    {
        return R::source_stage_detail::fourier_error(
            now.rounded.fourier_gross_resolution, previous.rounded.fourier_gross_resolution, tolerance, *f.mesh);
    };

    const auto isothermal = evaluate(0., true);
    const auto jitter = evaluate(3 * ulp, true);
    const auto rounded_only = evaluate(3 * ulp, false);
    EXPECT_EQ(jitter.rounded.gross_events, rounded_only.rounded.gross_events);
    // With rounding alone two facing intervals remove 2 ULPs from the 3-ULP jump.
    // Use half the remaining Kelvin gap as the strict tolerance to measure the inversion allowance.
    const double strict = .5 * ulp / (base + 3 * ulp);
    const auto rounding = compare(rounded_only, evaluate(0., false), strict);
    EXPECT_GT(f.sum(rounding.residual), 1.);
    if (rounding.winner)
        EXPECT_DOUBLE_EQ(rounding.residual, 2.);
    const auto accepted = compare(jitter, isothermal, strict);
    EXPECT_EQ(f.sum(accepted.residual), 0.);
    if (accepted.winner)
        EXPECT_DOUBLE_EQ(accepted.fourier_uncertainty, 2 * integrated_conductance * (ulp + 2 * root_radius));
    const auto resolved = evaluate(8 * ulp, true);
    EXPECT_GT(f.sum(compare(resolved, isothermal, strict).residual), 1.);
    const auto reversed = evaluate(-8 * ulp, true);
    const double near_zero = f.sum(compare(resolved, reversed, thermal_tolerance).residual);
    EXPECT_GT(near_zero, 0.);
    EXPECT_LT(near_zero, 1.);

    const auto hot = evaluate(1., true);
    const auto cold = evaluate(-1., true);
    for (const auto& change : {compare(hot, cold, thermal_tolerance), compare(cold, hot, thermal_tolerance)})
    {
        EXPECT_GT(f.sum(change.residual), 1.);
        if (change.winner)
        {
            const double scale = integrated_conductance * (base + 1.);
            EXPECT_EQ(change.winner->scale, scale);
            const double expected = 2. * integrated_conductance / (thermal_tolerance * scale);
            EXPECT_NEAR(change.residual, expected, 2e-12 * expected);
        }
    }

    // The signed packets still reproduce both directional receipt channels exactly.
    const auto check_directional_receipt = [&](const F::Receipt& receipt, double difference)
    {
        const auto& rounded = receipt.rounded;
        ASSERT_EQ(rounded.fourier_gross_resolution.size(), rounded.gross_events.size());
        R::source_stage_detail::validate_fourier_resolution(rounded.fourier_gross_resolution, rounded.gross_events);
        for (std::size_t c = 0; c < rounded.gross_events.size(); ++c)
        {
            const auto& stages = rounded.fourier_gross_resolution[c];
            ASSERT_EQ(stages.size(), 1u);
            const auto& stage = stages.front();
            ASSERT_EQ(stage.faces().size(), 1u);
            const bool lower = f.mesh->cell_centroid(static_cast<LO>(c)).z < .5;
            const double packet = (lower ? -1. : 1.) * integrated_conductance * difference;
            const auto& face = stage.faces().front();
            EXPECT_EQ(face.energy, packet);
            EXPECT_EQ(face.thermal_scale, integrated_conductance * std::max(base, base + difference));
            EXPECT_EQ(face.thermal_scale_exponent, 0);
            EXPECT_EQ(rounded.gross_events[c][stage.positive_channel()], std::max(0., packet));
            EXPECT_EQ(rounded.gross_events[c][stage.positive_channel() + 1], std::max(0., -packet));
        }
    };
    check_directional_receipt(resolved, 8 * ulp);
    check_directional_receipt(reversed, -8 * ulp);
    const auto& layout = resolved.rounded.fourier_gross_resolution;
    const auto unchanged_gross = R::source_stage_detail::event_error(
        resolved.rounded.gross_events, reversed.rounded.gross_events, 1e-8, layout, *f.mesh, {});
    EXPECT_EQ(f.sum(unchanged_gross.residual), 0.);
    if (!layout.empty() && !layout.front().empty())
    {
        auto inconsistent = resolved.rounded.gross_events;
        inconsistent.front()[layout.front().front().positive_channel()] += 1.;
        EXPECT_THROW(R::source_stage_detail::validate_fourier_resolution(layout, inconsistent), std::invalid_argument);
    }

    auto ordinary_current = resolved.rounded.gross_events, ordinary_previous = reversed.rounded.gross_events;
    for (std::size_t c = 0; c < ordinary_current.size(); ++c)
    {
        const bool lower = f.mesh->cell_centroid(static_cast<LO>(c)).z < .5;
        ordinary_current[c].push_back(lower ? 2. : 1.);
        ordinary_previous[c].push_back(1.);
    }
    const auto changed_gross =
        R::source_stage_detail::event_error(ordinary_current, ordinary_previous, .125, layout, *f.mesh, {});
    EXPECT_EQ(f.sum(changed_gross.residual), 4.);
    if (changed_gross.residual > 0.)
    {
        ASSERT_TRUE(changed_gross.winner);
        EXPECT_FALSE(changed_gross.winner->fourier_stage);
        EXPECT_EQ(changed_gross.winner->current_packet, 2.);
        EXPECT_EQ(changed_gross.winner->previous_packet, 1.);
    }
}

TEST(LowMachFaceTransportTest, FourierFaceValidationRejectsInvalidThermalScales)
{
    Flow::FourierFaceResolution face{
        .geometry_identity = 0, .energy = 1., .decrease = 0., .increase = 0., .thermal_scale = 2.};
    EXPECT_NO_THROW(R::source_stage_detail::validate_fourier_face(face));
    for (const double bad_scale :
        {0., -1., std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()})
    {
        face.thermal_scale = bad_scale;
        EXPECT_THROW(R::source_stage_detail::validate_fourier_face(face), std::invalid_argument);
    }
    face.energy = 0.;
    face.thermal_scale = 0.;
    EXPECT_NO_THROW(R::source_stage_detail::validate_fourier_face(face));
}

TEST(LowMachFaceTransportTest, SectionalRecoveryKeepsSmallResolvedHeatWithinTheKelvinScale)
{
    namespace N = R::native_eqmom_test;
    // Give the upper cell a large but admissible energy reference. Its
    // caloric seed can satisfy the energy test with a residual larger than
    // the lower cell's entire temperature increment times its heat capacity.
    constexpr double reference = 4096., conductance = 2.;
    N::Problem p(
        N::grid({0., 1., 2.}), [](Flow::Vector x)
        { return x.z < 1. ? N::Seed{{}, {}, {}, .75} : N::Seed{{}, {}, {}, .5, .25}; }, N::Scheme::KineticEuler);
    p.liquid = R::make_linear_compressible_mixture_liquid(p.catalog, N::bounds,
        [](std::span<const double> x)
        {
            return R::LinearCompressibleMixtureLiquid{N::initial_temperature, N::initial_pressure, N::liquid_density,
                N::heat_capacity, 0., 0., x[1] > 0 ? reference : N::reference_energy, 0., 0.};
        });
    for (auto& cell : p.initial.cells)
    {
        auto& liquid = cell.phases[N::liquid_phase];
        liquid.thermodynamics = p.liquid;
        if (liquid.moles[1] > 0)
            liquid.internal_energy = .75 * reference;
    }
    p.initialize();
    auto controls = p.reacting([](const auto&) { return R::EqmomEventBatch{}; });
    controls.maximum_correctors = 2;
    controls.source_identity = "small asymmetric heating";
    controls.source = [&](const R::CoupledReactionContext& context, double)
    {
        R::ReactionSourceInput source;
        source.heat.integratedEnergy =
            p.mesh->cell_centroid(static_cast<LO>(context.owned_cell)).z < 1. ? 0x1p-39 : 0x1p-37;
        return source;
    };
    const auto fingerprint = p.catalog->fingerprint();
    controls.face_transport = {{.identity = "weak contact",
        .schema_fingerprint = fingerprint,
        .physical_phase = N::liquid_phase,
        .fourier =
            R::MixtureFourierLaw{"constant conductance", 1, fingerprint, [](const auto&) { return conductance; }}}};
    N::Coupler controller(p.flow, std::move(controls));
    const auto epoch = p.mesh->geometry_epoch();
    const auto revision = p.flow->state().revision;
    const auto check_gross = [](const auto& trace)
    {
        ASSERT_EQ(trace.size(), 2u);
        EXPECT_LE(trace.back().normalized_residual, 1.);
        if (trace.back().winner)
            EXPECT_FALSE(trace.back().winner->fourier_stage);
    };
    const auto check_fourier = [&](const auto& history)
    {
        ASSERT_EQ(history.size(), 2u);
        EXPECT_FALSE(history.front().winner);
        ASSERT_TRUE(history.back().winner);
        const auto& face = *history.back().winner;
        EXPECT_EQ(face.fourier_stage, 0u);
        EXPECT_EQ(face.relative_tolerance, p.options.thermal_relative_tolerance);
        EXPECT_EQ(face.previous_packet, 0.);
        // The heat exceeds the numerical interval but stays within the Kelvin-scaled physical tolerance.
        const double magnitude = std::abs(face.current_packet);
        const double allowance = face.current_packet > 0 ? face.current_decrease + face.previous_increase
                                                         : face.current_increase + face.previous_decrease;
        const double reference_scale = conductance * N::dt * N::initial_temperature;
        EXPECT_GT(magnitude, 10 * allowance);
        EXPECT_NEAR(face.scale, reference_scale, 1e-10 * reference_scale);
        const double residual = (magnitude - allowance) / (face.relative_tolerance * face.scale);
        EXPECT_NEAR(history.back().normalized_residual, residual, 1e-10 * residual);
        EXPECT_GT(history.back().normalized_residual, 0.);
        EXPECT_LE(history.back().normalized_residual, 1.);
    };
    const auto trial = controller.preview(N::dt);
    const auto& diagnostics = trial.diagnostics().flow;
    EXPECT_EQ(diagnostics.source_evaluations, 2);
    EXPECT_LE(diagnostics.maximum_fourier_residual.value_or(std::numeric_limits<double>::infinity()), 1.);
    check_gross(diagnostics.gross_residual_evaluations);
    check_fourier(diagnostics.fourier_residual_evaluations);
    EXPECT_EQ(p.mesh->geometry_epoch(), epoch);
    EXPECT_EQ(p.flow->state().revision, revision);
    EXPECT_EQ(p.flow->state().time, 0.);
}

TEST(LowMachFaceTransportTest, AnnularCompositeFourierMatchesLinearNormalFluxAcrossALEEpochs)
{
    using Factory = S::AnnularSemiStructuredMeshFactory;
    Factory::Options geometry;
    geometry.inner_radius = .04;
    geometry.outer_radius = .09;
    geometry.bottom = .2;
    geometry.top = .25;
    geometry.xy_spacing = .01;
    geometry.z_spacing = .01;
    geometry.wall_layers = 3;
    geometry.first_layer_height = .002;
    geometry.growth_ratio = 1.5;
    geometry.coarsen_bottom_corners = true;
    const auto annulus = Factory(geometry).build();
    EXPECT_GT(annulus.counts.corner_cells, 0U);
    Flow::Mesh::DistributionOptions distribution;
    distribution.allow_empty_partitions = true;
    Fixture f(0, solvent, 0., std::make_shared<Flow::Mesh>(annulus.mesh, distribution));
    constexpr double conductivity = 2.5;
    const Flow::Mesh::Vec3 gradient{17., -11., 23.};
    F::LowMachFaceTransportAdapter adapter(f.mesh, f.catalog, molecular_contact(f, conductivity), f.bindings());
    const auto evaluate = [&]()
    {
        f.transport.new_geometry_epoch = f.mesh->geometry_epoch();
        for (std::size_t c = 0; c < f.thermal.cells.size(); ++c)
        {
            const auto cell = static_cast<LO>(c);
            f.transport.new_control_volumes[c] = f.mesh->cell_volume(cell);
            f.thermal.cells[c].phases[0].temperature = 300. + gradient.dot(f.mesh->cell_centroid(cell));
        }
        const auto receipt = adapter.preview(f.context(), f.post_chemistry);
        const auto& fourier_resolution = receipt.rounded.fourier_gross_resolution;
        EXPECT_EQ(fourier_resolution.size(), f.mesh->num_owned_cells());
        const double integrated_k = f.transport.time_step * conductivity;
        double expected_owners = 0, actual_owners = 0, cut_faces = 0, distinguishable_skew = 0, energy = 0, gross = 0;
        double joined_heat = 0.;
        const auto execution = S::acquire_mesh_execution(*f.mesh);
        for (std::size_t i = 0; i < f.mesh->num_faces(); ++i)
        {
            const auto face = static_cast<LO>(i);
            if (f.mesh->is_geometry_exterior_face(face))
                continue;
            const auto owner = f.mesh->owner_cell(face), neighbor = f.mesh->neighbor_cell(face);
            const bool owned_a = owner != Flow::Mesh::invalid_local_id() && f.mesh->is_owned_cell(owner);
            const bool owned_b = neighbor != Flow::Mesh::invalid_local_id() && f.mesh->is_owned_cell(neighbor);
            if (!(owned_a || owned_b))
                continue;
            expected_owners += f.mesh->is_owned_face(face);
            const auto packet = std::ranges::lower_bound(receipt.fourier_faces, f.mesh->face_geometry_global_id(face),
                {}, &F::FourierFaceLedger::geometry_identity);
            EXPECT_TRUE(packet != receipt.fourier_faces.end() &&
                        packet->geometry_identity == f.mesh->face_geometry_global_id(face));
            if (packet == receipt.fourier_faces.end())
                continue;
            const auto area_vector = f.mesh->face_area_vector_outward(face, owner);
            const double expected = -integrated_k * gradient.dot(area_vector);
            const double scale = integrated_k * area_vector.norm() * gradient.norm();
            EXPECT_NEAR(packet->energy, expected, 3e-11 * scale) << packet->geometry_identity;
            EXPECT_EQ(packet->owner.has_value(), owned_a);
            EXPECT_EQ(packet->neighbor.has_value(), owned_b);
            actual_owners += packet->owner.has_value();
            cut_faces += packet->owner.has_value() != packet->neighbor.has_value();
            const auto d = f.mesh->cell_centroid(neighbor) - f.mesh->cell_centroid(owner);
            const double maximum_temperature = 300. + std::max(gradient.dot(f.mesh->cell_centroid(owner)),
                                                          gradient.dot(f.mesh->cell_centroid(neighbor)));
            const double thermal_scale = integrated_k * area_vector.norm() / d.norm() * maximum_temperature;
            for (const auto c : {packet->owner, packet->neighbor})
                if (c && *c < fourier_resolution.size())
                {
                    const auto& stages = fourier_resolution[*c];
                    EXPECT_EQ(stages.size(), 1u);
                    if (stages.empty())
                        continue;
                    const auto records = stages.front().faces();
                    const auto record = std::ranges::lower_bound(
                        records, packet->geometry_identity, {}, &Flow::FourierFaceResolution::geometry_identity);
                    EXPECT_TRUE(record != records.end() && record->geometry_identity == packet->geometry_identity);
                    if (record != records.end())
                    {
                        EXPECT_EQ(record->thermal_scale_exponent, 0);
                        EXPECT_NEAR(record->thermal_scale, thermal_scale,
                            32 * std::numeric_limits<double>::epsilon() * thermal_scale);
                    }
                }
            const double uncorrected = -integrated_k * area_vector.norm() * gradient.dot(d) / d.norm();
            distinguishable_skew += std::abs(expected - uncorrected) > 1e-3 * scale;
            if (owned_a)
            {
                gross += std::abs(packet->energy);
                if (annulus.mesh->native_cell(f.mesh->cell_geometry_global_id(owner)).first !=
                    annulus.mesh->native_cell(f.mesh->cell_geometry_global_id(neighbor)).first)
                    joined_heat += std::abs(packet->energy);
            }
        }
        for (const auto& cell : receipt.rounded.sources)
            energy += cell.internal_energy[0];
        EXPECT_EQ(f.sum(actual_owners), f.sum(expected_owners));
        EXPECT_GT(f.sum(distinguishable_skew), 0.);
        EXPECT_GT(f.sum(joined_heat), 0.);
        if (f.mesh->owned_cell_map()->getComm()->getSize() > 1)
            EXPECT_GT(f.sum(cut_faces), 0.);
        EXPECT_NEAR(f.sum(energy), 0., 1e-13 * f.sum(gross));
        return receipt;
    };

    const auto fixed = evaluate();
    S::PlanarALEMeshMotion<Flow::Pack> motion(f.mesh);
    motion.begin_trial(geometry.top + .01, f.transport.time_step);
    const auto moved = evaluate();
    EXPECT_ANY_THROW(adapter.validate_receipt(fixed, f.context()));
    EXPECT_NE(moved.stamp.old_geometry_epoch, moved.stamp.new_geometry_epoch);
    EXPECT_EQ(fixed.fourier_faces.size(), moved.fourier_faces.size());
    double local_changes = 0;
    for (std::size_t i = 0; i < std::min(fixed.fourier_faces.size(), moved.fourier_faces.size()); ++i)
        local_changes += std::abs(fixed.fourier_faces[i].energy - moved.fourier_faces[i].energy) > 1e-10;
    EXPECT_GT(f.sum(local_changes), 0.);
    motion.rollback_trial();
    f.transport.old_geometry_epoch = f.mesh->geometry_epoch();
    const auto replay = evaluate();
    EXPECT_ANY_THROW(adapter.validate_receipt(moved, f.context()));
    EXPECT_EQ(fixed.rounded.gross_events, replay.rounded.gross_events);
}

TEST(LowMachFaceTransportTest, MovingCoarseFineJoinConductsThroughEveryTileEvenWithEqualCenterTemperatures)
{
    const auto geometry = S::test::coarse_fine_regions();
    Fixture f(0, solvent, 0., std::make_shared<Flow::Mesh>(geometry));
    constexpr double k = 2., height = 1.125;
    F::LowMachFaceTransportAdapter adapter(f.mesh, f.catalog, molecular_contact(f, k), f.bindings());
    S::PlanarALEMeshMotion<Flow::Pack> motion(f.mesh);
    motion.begin_trial(height, f.transport.time_step);
    f.transport.new_geometry_epoch = f.mesh->geometry_epoch();
    for (size_t c = 0; c < f.thermal.cells.size(); ++c)
    {
        const auto cell = static_cast<LO>(c);
        f.transport.new_control_volumes[c] = f.mesh->cell_volume(cell);
        const auto p = f.mesh->cell_centroid(cell);
        f.thermal.cells[c].phases[0].temperature = 300. + 2. * p.x + 8. * p.y;
    }
    const auto receipt = adapter.preview(f.context(), f.post_chemistry);
    double tiles = 0., equal = 0., heat = 0., net = 0.;
    for (const auto& packet : receipt.fourier_faces)
    {
        const auto face = packet.geometry_identity;
        const auto owner = geometry->owner_cell(face), neighbor = geometry->neighbor_cell(face);
        if (!packet.owner || geometry->native_cell(owner).first == geometry->native_cell(neighbor).first)
            continue;
        // The four fine owners lie to the right. Each outward area
        // vector is (-height/4, 0, 0), including both y = 1/4 cells
        // where the x and y parts of the temperature jump cancel.
        EXPECT_EQ(geometry->native_cell(owner).first, 1u);
        const auto d = geometry->cell_centroid(neighbor) - geometry->cell_centroid(owner);
        equal += 2. * d.x + 8. * d.y == 0.;
        ++tiles;
        const double expected = f.transport.time_step * k * 2. * height / 4.;
        EXPECT_NEAR(packet.energy, expected, 1.e-12 * expected);
        heat += packet.energy;
    }
    for (const auto& cell : receipt.rounded.sources)
        net += cell.internal_energy[0];
    EXPECT_EQ(f.sum(tiles), 4.);
    EXPECT_EQ(f.sum(equal), 2.);
    const double total = f.transport.time_step * k * 2. * height;
    EXPECT_NEAR(f.sum(heat), total, 1.e-12 * total);
    EXPECT_NEAR(f.sum(net), 0., 1.e-12 * total);
    motion.rollback_trial();
}

TEST(LowMachFaceTransportTest, SweptCornerHasOneMovingHeatPacketPerAngularSeamPair)
{
    using Factory = S::AnnularSemiStructuredMeshFactory;
    using Composite = Flow::Mesh::MultiRegion;
    using Join = S::Meshes::ExplicitConformingInterface;
    const auto annulus = Factory({.inner_radius = .04,
                                     .outer_radius = .25,
                                     .bottom = 0.,
                                     .top = .5,
                                     .xy_spacing = .14,
                                     .z_spacing = .2,
                                     .wall_layers = 2,
                                     .first_layer_height = .025,
                                     .growth_ratio = 1.25})
                             .build();
    // Isolate a native swept corner so that its first and last sectors
    // necessarily have different owners in a contiguous decomposition.
    const auto self = std::ranges::find_if(annulus.mesh->interfaces(),
        [](const auto& declaration)
        {
            const auto& join = std::get<Join>(declaration);
            return join.first_region == join.second_region;
        });
    ASSERT_NE(self, annulus.mesh->interfaces().end());
    auto seam = std::get<Join>(*self);
    const auto& corner = annulus.mesh->regions().at(seam.first_region);
    seam.first_region = seam.second_region = 0;
    const auto region =
        std::make_shared<Composite>(std::vector<Composite::Region>{corner}, std::vector<Composite::Interface>{seam});
    std::set<R::MixtureFaceGlobalId> faces;
    for (const auto& [a, b] : seam.faces)
    {
        const auto id = region->canonical_face({0, a});
        EXPECT_EQ(id, region->canonical_face({0, b}));
        EXPECT_TRUE(faces.insert(id).second);
    }
    ASSERT_FALSE(faces.empty());
    Fixture f(0, solvent, 0.,
        std::make_shared<Flow::Mesh>(region, Flow::Mesh::DistributionOptions{.allow_empty_partitions = true}));
    constexpr double k = 4., slope = 16.;
    auto options = molecular_contact(f, k);
    options.fourier->conductance = [&](const F::FaceContext& face)
    { return faces.contains(face.geometry_identity) ? k * face.area / face.center_distance : 0.; };
    F::LowMachFaceTransportAdapter adapter(f.mesh, f.catalog, options, f.bindings());
    S::PlanarALEMeshMotion<Flow::Pack> motion(f.mesh);
    const auto& edges = region->axial_edges();
    motion.begin_trial(edges.front() + 1.125 * (edges.back() - edges.front()), f.transport.time_step);
    f.transport.new_geometry_epoch = f.mesh->geometry_epoch();
    for (size_t c = 0; c < f.thermal.cells.size(); ++c)
    {
        const auto cell = static_cast<LO>(c);
        f.transport.new_control_volumes[c] = f.mesh->cell_volume(cell);
        f.thermal.cells[c].phases.front().temperature = 300. + slope * f.mesh->cell_centroid(cell).y;
    }
    const auto receipt = adapter.preview(f.context(), f.post_chemistry);
    double owners = 0., neighbors = 0., cuts = 0.;
    for (const auto& packet : receipt.fourier_faces)
    {
        if (!faces.contains(packet.geometry_identity))
        {
            EXPECT_EQ(packet.energy, 0.);
            continue;
        }
        const auto area = region->face_area_vector(packet.geometry_identity);
        const double expected = -f.transport.time_step * k * slope * area.y;
        EXPECT_GT(std::abs(expected), 0.);
        EXPECT_NEAR(packet.energy, expected, 3.e-11 * std::abs(expected));
        if (packet.owner)
        {
            ++owners;
            cuts += !packet.neighbor;
            EXPECT_EQ(receipt.rounded.sources.at(*packet.owner).internal_energy[0], -packet.energy);
        }
        if (packet.neighbor)
        {
            ++neighbors;
            EXPECT_EQ(receipt.rounded.sources.at(*packet.neighbor).internal_energy[0], packet.energy);
        }
    }
    EXPECT_EQ(f.sum(owners), faces.size());
    EXPECT_EQ(f.sum(neighbors), faces.size());
    if (f.mesh->owned_cell_map()->getComm()->getSize() > 1)
        EXPECT_EQ(f.sum(cuts), faces.size());
    motion.rollback_trial();
}

TEST(LowMachFaceTransportTest, CompositeFourierThermalCorrectorClosesFullNormalHeatDefectWithEmptyRanks)
{
    Fixture f(0, solvent, 0., three_skew_prisms());
    constexpr double conductivity = 1.3e6;
    const Flow::Mesh::Vec3 gradient{4., -9., 0.};
    const double dt = f.transport.time_step;
    F::LowMachFaceTransportAdapter adapter(
        f.mesh, f.catalog, molecular_contact(f, conductivity), f.bindings(), R::PhaseThermalMode::Equilibrium);
    const auto comm = f.mesh->owned_cell_map()->getComm();
    EXPECT_EQ(f.sum(f.mesh->num_owned_cells() == 0), std::max(0, comm->getSize() - 3));
    std::vector<double> expected_temperature, expected_heat, capacity;
    for (std::size_t c = 0; c < f.thermal.cells.size(); ++c)
    {
        const auto cell = static_cast<LO>(c);
        expected_temperature.push_back(300. + gradient.dot(f.mesh->cell_centroid(cell)));
        double heat = 0;
        for (const auto face : f.mesh->faces(cell))
            if (!f.mesh->is_geometry_exterior_face(face))
                heat += dt * conductivity * gradient.dot(f.mesh->face_area_vector_outward(face, cell));
        expected_heat.push_back(heat);
        capacity.push_back(f.mesh->cell_volume(cell) * 1000. * 4200.);
    }
    for (int iteration = 0; iteration < 16; ++iteration)
    {
        const std::array stages{std::make_shared<const F::Receipt>(adapter.preview(f.context(), f.post_chemistry))};
        auto recovered = f.thermal;
        for (std::size_t c = 0; c < recovered.cells.size(); ++c)
        {
            const double heat = stages[0]->rounded.sources[c].internal_energy[0];
            recovered.cells[c].phases[0].temperature =
                expected_temperature[c] + (heat - expected_heat[c]) / capacity[c];
        }
        R::fourier_thermal_detail::correct(*f.mesh, dt, R::PhaseThermalMode::Equilibrium, stages, recovered);
        f.thermal = std::move(recovered);
    }
    const auto converged = adapter.preview(f.context(), f.post_chemistry);
    for (std::size_t c = 0; c < f.thermal.cells.size(); ++c)
    {
        EXPECT_NEAR(f.thermal.cells[c].phases[0].temperature, expected_temperature[c],
            256 * std::numeric_limits<double>::epsilon() * expected_temperature[c]);
        EXPECT_NEAR(converged.rounded.sources[c].internal_energy[0], expected_heat[c],
            2e-11 * dt * conductivity * gradient.norm());
    }
}

TEST(LowMachFaceTransportTest, CompositeFourierSkewStencilExcludesAbsentPhasesAndBoundsThermalJitter)
{
    Fixture f(0, solvent, 0., three_skew_prisms());
    auto options = molecular_contact(f, 2.5);
    F::LowMachFaceTransportAdapter adapter(
        f.mesh, f.catalog, options, f.bindings(), R::PhaseThermalMode::Equilibrium, F::FaceTopology::NonPeriodic, true);
    const double ulp = std::nextafter(300., 301.) - 300.;
    const std::vector<std::vector<double>> resolution(f.thermal.cells.size(), {2 * ulp});
    const auto context = [&]
    {
        auto result = f.context();
        result.conditioned_temperature_resolution_K = resolution;
        return result;
    };
    const auto evaluate = [&](double perturbation)
    {
        for (std::size_t c = 0; c < f.thermal.cells.size(); ++c)
            if (f.mesh->cell_geometry_global_id(static_cast<LO>(c)) == 0)
                f.thermal.cells[c].phases[0].temperature = 300. + perturbation;
        return adapter.preview(context(), f.post_chemistry);
    };
    const auto uniform = evaluate(0.);
    const auto jitter = evaluate(2 * ulp);
    const auto resolved = evaluate(64 * ulp);
    const auto error = [&](const F::Receipt& receipt, double tolerance)
    {
        return R::source_stage_detail::fourier_error(
            receipt.rounded.fourier_gross_resolution, uniform.rounded.fourier_gross_resolution, tolerance, *f.mesh);
    };
    constexpr double thermal_tolerance = 1e-8;
    const double strict = .5 * ulp / 300.;
    EXPECT_DOUBLE_EQ(f.sum(error(jitter, strict).residual), 0.);
    EXPECT_GT(f.sum(error(resolved, strict).residual), 1.);
    const double microscopic = f.sum(error(resolved, thermal_tolerance).residual);
    EXPECT_GT(microscopic, 0.);
    EXPECT_LT(microscopic, 1.);
    EXPECT_GT(f.sum(error(evaluate(1.), thermal_tolerance).residual), 1.);
    double perturbed_contact = 0;
    for (const auto& face : jitter.fourier_faces)
    {
        EXPECT_GE(face.energy, -face.increase);
        EXPECT_LE(face.energy, face.decrease);
        if (face.owner && face.energy != 0)
            ++perturbed_contact;
    }
    EXPECT_EQ(f.sum(perturbed_contact), 3.);

    for (std::size_t c = 0; c < f.thermal.cells.size(); ++c)
        if (f.mesh->cell_geometry_global_id(static_cast<LO>(c)) == 0)
            f.post_chemistry[c] = R::CellSpeciesState(*f.catalog);
    const auto absent = adapter.preview(context(), f.post_chemistry);
    double conducting_contacts = 0;
    for (const auto& face : absent.fourier_faces)
    {
        EXPECT_DOUBLE_EQ(face.energy, 0.);
        if (face.owner && face.conductance > 0)
            ++conducting_contacts;
    }
    EXPECT_EQ(f.sum(conducting_contacts), 1.);
}

TEST(LowMachFaceTransportTest, FourierThermalCorrectionKeepsInversionResolutionInItsConnectedContacts)
{
    Fixture f(4);
    auto controls = f.options();
    controls.diffusion.reset();
    controls.fourier->conductance = [](const F::FaceContext& face) { return face.center[2] == .5 ? 0. : 2.; };
    F::LowMachFaceTransportAdapter adapter(
        f.mesh, f.catalog, std::move(controls), f.bindings(), R::PhaseThermalMode::Equilibrium);
    const std::array stages{std::make_shared<const F::Receipt>(adapter.preview(f.context(), f.post_chemistry))};
    auto guess = f.thermal;
    constexpr double recovered_radius = .5 * std::numeric_limits<double>::epsilon() * 301.;
    std::vector<std::vector<double>> resolution(guess.cells.size(), {0.});
    for (std::size_t c = 0; c < guess.cells.size(); ++c)
    {
        guess.cells[c].phases[0].temperature += 1.;
        if (f.mesh->cell_centroid(static_cast<LO>(c)).z > .5)
            resolution[c][0] = recovered_radius;
    }
    R::fourier_thermal_detail::correct(
        *f.mesh, f.transport.time_step, R::PhaseThermalMode::Equilibrium, stages, guess, .5, resolution);
    for (std::size_t c = 0; c < guess.cells.size(); ++c)
    {
        EXPECT_DOUBLE_EQ(guess.cells[c].phases[0].temperature, 300.5);
        if (f.mesh->cell_centroid(static_cast<LO>(c)).z < .5)
            EXPECT_EQ(resolution[c][0], 0.);
        else
        {
            const double capacity = stages[0]->fourier_thermal->at(c).capacity;
            const double local_response = capacity / (capacity + 2. * f.transport.time_step);
            EXPECT_DOUBLE_EQ(resolution[c][0], .5 * local_response * recovered_radius);
        }
    }
}

TEST(LowMachFaceTransportTest, HeldTemperatureKeepsItsContactBoundsUntilAdoptingTheNextPressureRoot)
{
    Fixture f;
    auto options = molecular_contact(f, 2.);
    F::LowMachFaceTransportAdapter adapter(f.mesh, f.catalog, options, f.bindings());
    R::fourier_thermal_detail::TemperatureResolution resolution;
    const auto contacts = [&]
    {
        auto context = f.context();
        context.conditioned_temperature_resolution_K = resolution.guess();
        return adapter.preview(context, f.post_chemistry).fourier_faces;
    };
    const auto nc = f.thermal.cells.size();
    constexpr double raw = 0x1p-40;
    resolution.begin_recovery(true).assign(nc, {raw});
    // A damped thermal update has reduced the local root contribution.
    for (auto& phase : resolution.advance_guess())
        phase.front() *= .25;
    const auto initial = contacts();
    for (const auto factor : {2., 4.})
    {
        resolution.begin_recovery(true).assign(nc, {factor * raw});
        const auto held = contacts();
        EXPECT_EQ(held.size(), initial.size());
        for (size_t i = 0; i < held.size(); ++i)
        {
            EXPECT_EQ(held[i].energy, initial.at(i).energy);
            EXPECT_EQ(held[i].decrease, initial.at(i).decrease);
            EXPECT_EQ(held[i].increase, initial.at(i).increase);
        }
    }
    EXPECT_EQ(resolution.advance_guess().size(), nc);
    const auto updated = contacts();
    double increased = 0.;
    for (size_t i = 0; i < updated.size(); ++i)
    {
        EXPECT_EQ(updated[i].energy, initial.at(i).energy);
        EXPECT_GT(updated[i].decrease, initial.at(i).decrease);
        EXPECT_GT(updated[i].increase, initial.at(i).increase);
        increased += updated[i].owner.has_value();
    }
    EXPECT_EQ(f.sum(increased), 1.);
    // Ordinary updates can reuse the consumed buffer directly.
    const auto* storage = resolution.guess().data();
    auto& next = resolution.begin_recovery(false);
    EXPECT_EQ(next.data(), storage);
    for (auto& phase : next)
        phase.front() = .25 * raw;
    EXPECT_EQ(resolution.advance_guess().size(), nc);
    const auto restored = contacts();
    for (size_t i = 0; i < restored.size(); ++i)
        EXPECT_EQ(restored[i].decrease, initial.at(i).decrease);
}

TEST(LowMachFaceTransportTest, OrderedStagesConsumeActualPriorStateInsteadOfReservingOneSharedBase)
{
    Fixture f;
    auto controls = f.options(false);
    F::LowMachFaceTransportAdapter first(f.mesh, f.catalog, controls, f.bindings());
    controls.identity = "second ordered same-carrier diffusion stage";
    F::LowMachFaceTransportAdapter second(f.mesh, f.catalog, controls, f.bindings());
    const std::array<const F::LowMachFaceTransportAdapter*, 2> stages{&first, &second};
    const auto result = F::compose_post_chemistry_faces(f.context(), *f.catalog, stages,
        [&](const Flow::SourceStageContext&, F::LocalChemistryStage& prepared)
        { f.prepare_ordered_chemistry(prepared, 1); });
    ASSERT_EQ(result.faces.size(), 2U);
    for (const auto& event : result.faces[0]->diffusion.faces)
        EXPECT_NEAR(event.moles[1], .02734375, 2e-15);
    for (const auto& event : result.faces[1]->diffusion.faces)
        EXPECT_NEAR(event.moles[1], .025634765625, 2e-15); // Updated concentration gap 1.640625, not 1.75.
    for (std::size_t c = 0; c < result.post_faces.size(); ++c)
    {
        const bool lower = f.mesh->cell_global_id(static_cast<LO>(c)) == 0;
        EXPECT_NEAR(result.post_faces[c].amount(*f.catalog, one, R::SpeciesPhase::Dissolved),
            lower ? .822021484375 : .052978515625, 2e-14);
        EXPECT_EQ(result.result.gross_events[c].size(), 26U); // 2 chemical + 2*(2*3+6) face events.
        EXPECT_EQ(result.post_faces[c].amounts, result.faces.back()->diffusion.state[c].amounts);
    }
}

TEST(LowMachFaceTransportTest, FourierCapacityUsesOrderedDonorsAndFixedPressurePhaseGroup)
{
    constexpr double capacity_slope = 1e6, cv = 20, gas_constant = 8, gas_pressure = 140000;
    Fixture f(2, solvent, capacity_slope);
    const auto ns = f.catalog->species().size();
    const auto gas = R::make_ideal_gas_mixture(f.catalog, std::vector<R::IdealGasCaloricSpecies>(ns, {cv, 300., 0.}),
        {275, 450, 10000, 2000000}, R::EnergyConvention::SensibleEnergy, gas_constant);
    auto bindings = f.bindings();
    bindings.push_back(std::vector<R::DiffusionCompartment>(ns, {R::SpeciesPhase::Resolved, {}}));
    for (std::size_t c = 0; c < f.thermal.cells.size(); ++c)
    {
        const bool lower = f.mesh->cell_global_id(static_cast<LO>(c)) == 0;
        const double gas_amount = lower ? 2 : 3;
        auto& liquid = f.thermal.cells[c].phases[0];
        const double temperature = liquid.temperature;
        // This is a lagged intensive guess. Its stored composition is not the current stage inventory.
        liquid.moles[0] -= 6;
        liquid.moles[1] += 3;
        f.thermal.cells[c].phases.push_back(
            {gas, {4 * gas_amount, 0, 0}, gas_pressure, 4 * gas_amount * cv * (temperature - 300), temperature});
        f.transport.cells[c].phases.push_back(
            {{gas_amount, 0, 0}, gas_amount * cv * (temperature - 300), .25, std::nullopt});
        auto& donor = f.post_chemistry[c];
        donor.set_amount(*f.catalog, solvent, R::SpeciesPhase::Resolved, gas_amount);
        const auto raw_slot = F::raw_amount_slot(*f.catalog, donor, solvent, {R::SpeciesPhase::Resolved, {}});
        f.post_source_parts[c].at(raw_slot) = {gas_amount, 0};
    }
    auto diffusion_options = f.options(false);
    diffusion_options.diffusion->primary_species = {one};
    diffusion_options.diffusion->molar_conductance = [](const auto&) { return std::vector{0., .125, 0.}; };
    F::LowMachFaceTransportAdapter diffusion(f.mesh, f.catalog, diffusion_options, bindings);
    // Chemistry leaves 0.875 mol of the first solute below and none above. A
    // .125 s by .125 m3/s contact at .5 m3 per cell moves d upward, while
    // the half-molar-mass counter moves 2d downward. Each liquid stays at 500 kg.
    constexpr double d = .125 * .125 * (.875 / .5);
    constexpr double expected_conductance = 2 + .875 - 2 * d;
    constexpr double expected_heat = .125 * expected_conductance * 100;
    const auto comm = f.mesh->owned_cell_map()->getComm();
    EXPECT_EQ(f.sum(f.mesh->num_owned_cells() == 0 ? 1. : 0.), std::max(0, comm->getSize() - 2));
    for (const auto mode : {R::PhaseThermalMode::Equilibrium, R::PhaseThermalMode::SeparatePhaseTemperatures})
    {
        SCOPED_TRACE(static_cast<int>(mode));
        const bool equilibrium = mode == R::PhaseThermalMode::Equilibrium;
        int conductance_calls = 0;
        auto fourier_options = f.options();
        fourier_options.identity = "Fourier contact after ordered liquid diffusion";
        fourier_options.diffusion.reset();
        fourier_options.fourier->conductance = [&conductance_calls](const auto& face)
        {
            ++conductance_calls; // Instrumentation only.
            return 2 + std::abs(face.owner.physical_moles[1] - face.neighbor.physical_moles[1]);
        };
        F::LowMachFaceTransportAdapter fourier(f.mesh, f.catalog, fourier_options, bindings, mode);
        const std::array<const F::LowMachFaceTransportAdapter*, 2> stages{&diffusion, &fourier};
        const auto composed = F::compose_post_chemistry_faces(f.context(), *f.catalog, stages,
            [&](const Flow::SourceStageContext&, F::LocalChemistryStage& prepared)
            { f.prepare_ordered_chemistry(prepared, bindings.size()); });
        EXPECT_EQ(f.sum(conductance_calls), 1);
        ASSERT_EQ(composed.faces.size(), stages.size());
        const auto& receipt = *composed.faces.back();
        for (const auto& contact : receipt.fourier_faces)
            EXPECT_DOUBLE_EQ(contact.conductance, expected_conductance);
        EXPECT_TRUE(receipt.fourier_thermal.has_value());
        const auto rows = receipt.fourier_thermal
                              ? std::span<const F::FourierCellLinearization>(*receipt.fourier_thermal)
                              : std::span<const F::FourierCellLinearization>{};
        const auto nc = f.mesh->num_owned_cells();
        EXPECT_EQ(rows.size(), nc);
        double local_heat = 0;
        for (std::size_t c = 0; c < std::min(rows.size(), nc); ++c)
        {
            const bool lower = f.mesh->cell_global_id(static_cast<LO>(c)) == 0;
            const double one_moles = lower ? .875 - d : d;
            const double two_moles = lower ? .0625 : .5;
            const double counter_moles = lower ? 49998 + 2 * d : 49998 - 2 * d;
            const double x_one = one_moles / (one_moles + two_moles + counter_moles);
            const double liquid_capacity = 500 * (4200 + capacity_slope * x_one);
            // At fixed p, d(U+pV)/dT for an ideal gas is n*cv + n*R.
            const double gas_capacity = (lower ? 2 : 3) * (cv + gas_constant);
            EXPECT_NEAR(rows[c].capacity, liquid_capacity + (equilibrium ? gas_capacity : 0), 1e-8);
            EXPECT_DOUBLE_EQ(rows[c].temperature, lower ? 300 : 400);
            EXPECT_DOUBLE_EQ(rows[c].minimum_temperature, equilibrium ? 275 : 250);
            EXPECT_DOUBLE_EQ(rows[c].maximum_temperature, equilibrium ? 450 : 600);
            const auto& packets = receipt.cells[c].fourier_energy;
            EXPECT_EQ(packets.size(), 1U);
            for (const double packet : packets)
            {
                EXPECT_DOUBLE_EQ(packet, lower ? expected_heat : -expected_heat);
                local_heat += packet;
            }
            const auto& intervals = composed.result.fourier_gross_resolution.at(c);
            EXPECT_EQ(intervals.size(), 1U);
            if (!intervals.empty())
                EXPECT_EQ(intervals.front().face_stage(), 1U);
        }
        EXPECT_EQ(f.sum(local_heat), 0);
    }
}

TEST(LowMachFaceTransportTest, SectionalFourierUsesLaplaceVolumesAndFixedCarrierPressureCapacity)
{
    namespace N = R::native_eqmom_test;
    constexpr auto gas = N::bubble_phase;
    constexpr double pressure = N::initial_pressure, gas_mass = .375, liquid_mass = .75;
    const auto sigma = [](double t) { return .125 - .0625 * (t - 2.); };
    // Two distinct masses in separate segments, with unit molar mass and gas constant.
    // Independently bisect (4 pi/3) r^2 (p_l r + 2 sigma(T)) = m T for each sphere.
    const auto volume = [&](double t)
    { return .25 * N::sphere_volume(.5, t, pressure, sigma(t)) + .125 * N::sphere_volume(2., t, pressure, sigma(t)); };
    N::Problem p(
        N::grid({0., 1., 2.}), [](Flow::Vector) { return N::Seed{{{.25, .5}, {.125, 2.}}, {}, {}, .5, .25}; },
        N::Scheme::NativeImplicit, false, true);
    const auto& catalog = *p.catalog;
    // The carrier pressure of 8 Pa cannot be passed directly to this EOS. Both bubble pressures exceed 8.25 Pa.
    const auto sectional = R::make_ideal_gas_mixture(p.catalog,
        std::vector<R::IdealGasCaloricSpecies>(3, {N::heat_capacity, 2., N::reference_energy}), {1., 4., 8.25, 128.},
        R::EnergyConvention::IncludesFormationEnergy, 1.);
    p.options.eqmom_surface_tension_laws[gas] = std::make_shared<const R::SurfaceTensionLaw>("linear sectional tension",
        1, 1.5, 3., false, [sigma](double t) { return R::SurfaceTensionPoint{sigma(t), -.0625}; });
    using Phase = R::SpeciesPhase;
    const F::PhaseBindings bindings{{{Phase::Liquid, {}}, {Phase::Dissolved, {}}, {Phase::Liquid, {}}},
        std::vector<R::DiffusionCompartment>(3, {Phase::Dispersed, N::family_name}), {}};
    Flow::TransportSnapshot transport;
    transport.schema_fingerprint = catalog.fingerprint();
    transport.old_geometry_epoch = transport.new_geometry_epoch = p.mesh->geometry_epoch();
    transport.time_step = N::dt;
    transport.stage = {"sectional Fourier contact", 1, 1, 0};
    std::vector<R::CellSpeciesState> donors;
    for (std::size_t c = 0; c < p.initial.cells.size(); ++c)
    {
        auto& cell = p.initial.cells[c];
        const double t = p.mesh->cell_centroid(static_cast<LO>(c)).z < 1. ? 2. : 2.25;
        const double carrier = (1. - liquid_mass / N::liquid_density - volume(t)) * pressure / t;
        cell.phases[gas].thermodynamics = sectional;
        cell.phases[N::carrier_phase].moles[2] = carrier;
        auto& donor = donors.emplace_back(catalog);
        donor.set_amount(catalog, 1, Phase::Liquid, .5);
        donor.set_amount(catalog, N::dissolved_species, Phase::Dissolved, .25);
        donor.dispersedPopulations.push_back({N::family_name, cell.phases[gas].moles});
        transport.old_control_volumes.push_back(1.);
        transport.new_control_volumes.push_back(1.);
        auto& inventory = transport.cells.emplace_back();
        const std::array mass{liquid_mass, gas_mass, carrier};
        for (std::size_t a = 0; a < cell.phases.size(); ++a)
        {
            auto& phase = cell.phases[a];
            phase.temperature = t;
            phase.internal_energy = mass[a] * (N::reference_energy + N::heat_capacity * (t - 2.));
            inventory.phases.push_back(
                {phase.moles, phase.internal_energy, 99., cell.phase_numbers[a], {}, cell.eqmom_shape[a]});
        }
        // The lagged thermal guess has no current shape, count or gas inventory.
        cell.phases[gas].moles[1] *= 2.;
        cell.phase_numbers[gas].reset();
        cell.eqmom_shape[gas].reset();
    }
    EXPECT_EQ(N::sum(*p.mesh, int(donors.empty())), std::max(0, N::ranks() - 2));
    for (const auto selected : {gas, N::liquid_phase})
    {
        SCOPED_TRACE(selected);
        int calls = 0;
        const auto contact = [&](const F::FaceContext& face)
        {
            ++calls;
            if (selected == gas)
                for (const auto* side : {&face.owner, &face.neighbor})
                {
                    const double v = volume(side->temperature);
                    EXPECT_EQ(side->absolute_pressure, pressure);
                    EXPECT_NEAR(side->phase_volume, v, 2e-9 * v);
                    EXPECT_NEAR(side->density, gas_mass / v, 2e-9 * gas_mass / v);
                }
            return 2.;
        };
        const F::Options options{"sectional contact", 1, catalog.fingerprint(), selected, {},
            F::FourierLaw{"fixed conductance", 1, catalog.fingerprint(), contact}};
        F::LowMachFaceTransportAdapter adapter(p.mesh, p.catalog, options, bindings, R::PhaseThermalMode::Equilibrium,
            F::FaceTopology::NonPeriodic, false, &p.options);
        const Flow::SourceStageContext context{transport, p.initial, *p.mesh};
        const auto receipt = adapter.preview(context, donors);
        EXPECT_EQ(N::sum(*p.mesh, calls), 1);
        EXPECT_TRUE(receipt.fourier_thermal);
        if (receipt.fourier_thermal)
        {
            const auto& rows = *receipt.fourier_thermal;
            EXPECT_EQ(rows.size(), donors.size());
            for (std::size_t c = 0; c < std::min(rows.size(), donors.size()); ++c)
            {
                const auto& cell = p.initial.cells[c];
                const double t = cell.phases[gas].temperature;
                const double carrier = cell.phases[N::carrier_phase].moles[2];
                const auto enthalpy = [&](double temperature)
                {
                    const double u = (liquid_mass + gas_mass + carrier) *
                                     (N::reference_energy + N::heat_capacity * (temperature - 2.));
                    return u + pressure * (liquid_mass / N::liquid_density + volume(temperature)) +
                           carrier * temperature;
                };
                const double h = 1e-5 * t;
                const double expected = (enthalpy(t + h) - enthalpy(t - h)) / (2. * h);
                EXPECT_NEAR(rows[c].capacity, expected, 2e-8 * expected);
                EXPECT_EQ(rows[c].temperature, t);
                EXPECT_EQ(rows[c].minimum_temperature, 1.5);
                EXPECT_EQ(rows[c].maximum_temperature, 3.);
                const auto& packets = receipt.cells[c].fourier_energy;
                EXPECT_EQ(packets.size(), 1u);
                for (double packet : packets)
                    EXPECT_EQ(packet, t == 2. ? .0625 : -.0625); // dt * 2 W/K * 0.25 K.
            }
        }
        auto inconsistent = donors;
        for (std::size_t c = 0; c < inconsistent.size(); ++c)
            if (p.mesh->cell_centroid(static_cast<LO>(c)).z > 1.)
                inconsistent[c].dispersedPopulations.front().amounts[1] *= .5;
        EXPECT_THROW((void) adapter.preview(context, inconsistent), std::exception);
    }
}

TEST(LowMachFaceTransportTest, MissingCounterRejectsCollectivelyWhileExplicitZeroIsAnOrdinaryFiniteDonor)
{
    Fixture f(2, R::SpeciesId{0});
    const auto comm = f.mesh->owned_cell_map()->getComm();
    const int local_empty_rank = f.mesh->num_owned_cells() == 0 ? comm->getRank() : -1;
    int empty_rank = -1;
    Teuchos::reduceAll(*comm, Teuchos::REDUCE_MAX, 1, &local_empty_rank, &empty_rank);
    const int invalid_rank = empty_rank >= 0 ? empty_rank : 0;
    auto missing = f.options(false);
    if (comm->getRank() == invalid_rank)
        missing.diffusion->binding.counterSpecies.reset();
    EXPECT_ANY_THROW((void) F::LowMachFaceTransportAdapter(f.mesh, f.catalog, missing, f.bindings()));
    auto explicit_zero = f.options(false);
    ASSERT_TRUE(explicit_zero.diffusion->binding.counterSpecies.has_value());
    EXPECT_EQ(*explicit_zero.diffusion->binding.counterSpecies, 0U);
    explicit_zero.diffusion->primary_species = {one};
    explicit_zero.diffusion->molar_conductance = [](const auto&) { return std::vector<double>{0., .125, 0.}; };
    F::LowMachFaceTransportAdapter adapter(f.mesh, f.catalog, explicit_zero, f.bindings());
    const auto receipt = adapter.preview(f.context(), f.post_chemistry);
    for (const auto& face : receipt.diffusion.faces)
    {
        EXPECT_NEAR(face.counterMoles, -.0546875, 2e-14);
        EXPECT_NEAR(face.enthalpy, -229.6875, 1e-10);
    }
    double counter_change = 0;
    for (const auto& cell : receipt.diffusion.cells)
        counter_change += cell.change.amount(*f.catalog, 0, R::SpeciesPhase::Liquid);
    EXPECT_DOUBLE_EQ(f.sum(counter_change), 0.);
}

TEST(LowMachFaceTransportTest, CustomAllocationCannotHideALostJouleAfterLargeFaceCancellation)
{
    const R::SpeciesCatalog catalog(std::vector<R::SpeciesDefinition>{
        {73, "manufactured caloric carrier", .01, {{"X", 1}}, {R::SpeciesPhase::Liquid}}});
    const double large = std::ldexp(1., 60);
    F::LocalSourceAccumulator sums;
    sums.reset(1, 1, 1);
    sums.declare_energy(0, large);
    sums.declare_energy(0, 1.); // Original independent physical channel, absent from the lossy custom allocation.
    sums.add_allocated_energy(0, 0, large);
    F::Receipt face;
    face.physical_phase = 0;
    face.cells.resize(1);
    face.cells[0].fourier_energy = {-large};
    sums.add_faces(face, catalog);
    // Net declared budget is 1 J; final rounded packet would be zero. Gross turnover cannot set the tolerance.
    EXPECT_THROW((void) sums.finalize(), std::invalid_argument);
}

TEST(LowMachFaceTransportTest, DefaultRawEnergyChannelsPreserveOneJouleAfterFaceCancellation)
{
    const R::SpeciesCatalog catalog(std::vector<R::SpeciesDefinition>{
        {73, "manufactured caloric carrier", .01, {{"X", 1}}, {R::SpeciesPhase::Liquid}}});
    const double large = std::ldexp(1., 60);
    F::LocalSourceAccumulator sums;
    sums.reset(1, 1, 1);
    sums.add_energy(0, 0, large);
    sums.add_energy(0, 0, 1.);
    F::Receipt face;
    face.physical_phase = 0;
    face.cells.resize(1);
    face.cells[0].fourier_energy = {-large};
    sums.add_faces(face, catalog);
    const auto packets = sums.finalize();
    ASSERT_EQ(packets.size(), 1U);
    ASSERT_EQ(packets[0].internal_energy.size(), 1U);
    EXPECT_DOUBLE_EQ(packets[0].internal_energy[0], 1.);
}
TEST(LowMachFaceTransportTest, ComposedDiffusionEnergyRetainsTheExactProductResidual)
{
    const R::SpeciesCatalog catalog(
        std::vector<R::SpeciesDefinition>{{73, "caloric carrier", .01, {{"X", 1}}, {R::SpeciesPhase::Liquid}}});
    F::LocalSourceAccumulator sums;
    sums.reset(1, 1, 1);
    F::Receipt face;
    face.physical_phase = 0;
    face.cells.resize(1);
    // (2^40+1)(2^40-1) - 2^80 is exactly -1 J.
    face.cells[0].diffusion_energy = {{0x1p40 + 1, 0x1p40 - 1}};
    face.cells[0].fourier_energy = {-0x1p80};
    sums.add_faces(face, catalog);
    const auto packets = sums.finalize();
    EXPECT_EQ(packets.at(0).internal_energy.at(0), -1.);
}

TEST(LowMachFaceTransportTest, ReceiptBindsItsProducingAdapterAndPhysicalPhase)
{
    Fixture f;
    const auto ns = f.catalog->species().size();
    const auto gas = R::make_ideal_gas_mixture(f.catalog, std::vector<R::IdealGasCaloricSpecies>(ns, {20., 300., 0.}),
        {250, 600, 10000, 2000000}, R::EnergyConvention::SensibleEnergy);
    auto bindings = f.bindings();
    bindings.push_back(std::vector<R::DiffusionCompartment>(ns, {R::SpeciesPhase::Resolved, {}}));
    for (std::size_t c = 0; c < f.thermal.cells.size(); ++c)
    {
        // A real second physical role with no occupied stock: its EOS and h laws are not needed.
        f.thermal.cells[c].phases.push_back({gas, std::vector<double>(ns), 100000., 0., 0.});
        f.transport.cells[c].phases.push_back({std::vector<double>(ns), 0., 0., std::nullopt});
    }
    const auto first_options = f.options(false);
    auto other_options = first_options;
    other_options.identity = "distinct retained ordered option instance";
    other_options.diffusion->binding.identity = "half the first conductance";
    other_options.diffusion->molar_conductance = [](const auto&) { return std::vector<double>{0., .0625, .0625}; };
    auto empty_options = f.options();
    empty_options.identity = "explicit absent gas contact";
    empty_options.physical_phase = 1;
    empty_options.diffusion.reset();
    empty_options.fourier->conductance = [](const auto&) { return 0.; };
    F::LowMachFaceTransportAdapter first(f.mesh, f.catalog, first_options, bindings);
    F::LowMachFaceTransportAdapter other(f.mesh, f.catalog, other_options, bindings);
    F::LowMachFaceTransportAdapter empty(f.mesh, f.catalog, empty_options, bindings);
    const auto first_receipt = first.preview(f.context(), f.post_chemistry);
    const auto other_receipt = other.preview(f.context(), f.post_chemistry);
    const auto empty_receipt = empty.preview(f.context(), f.post_chemistry);
    EXPECT_EQ(first_receipt.stamp, other_receipt.stamp);
    EXPECT_EQ(first_receipt.stamp, empty_receipt.stamp);
    EXPECT_EQ(first_receipt.physical_phase, other_receipt.physical_phase);
    EXPECT_NE(first_receipt.physical_phase, empty_receipt.physical_phase);
    EXPECT_NO_THROW(first.validate_receipt(first_receipt, f.context()));
    EXPECT_NO_THROW(other.validate_receipt(other_receipt, f.context()));
    EXPECT_NO_THROW(empty.validate_receipt(empty_receipt, f.context()));
    EXPECT_ANY_THROW(first.validate_receipt(other_receipt, f.context()));
    EXPECT_ANY_THROW(other.validate_receipt(first_receipt, f.context()));
    EXPECT_ANY_THROW(first.validate_receipt(empty_receipt, f.context()));
    EXPECT_ANY_THROW(empty.validate_receipt(first_receipt, f.context()));
    auto wrong_phase = first_receipt;
    wrong_phase.physical_phase = 1;
    EXPECT_ANY_THROW(first.validate_receipt(wrong_phase, f.context()));
    // Rejected foreign receipts cannot consume or invalidate their valid originals.
    EXPECT_NO_THROW(first.validate_receipt(first_receipt, f.context()));
    EXPECT_NO_THROW(other.validate_receipt(other_receipt, f.context()));
    EXPECT_NO_THROW(empty.validate_receipt(empty_receipt, f.context()));
}

TEST(LowMachFaceTransportTest, NativeInteriorPeriodicSeamsRejectBeforeLawsEvenWithEmptyOwners)
{
    Fixture f;
    auto options = f.options();
    int calls = 0;
    options.diffusion->molar_conductance = [&calls](const auto&)
    {
        ++calls; // Instrumentation only; no external physical state.
        return std::vector<double>{0., .125, .125};
    };
    options.fourier->conductance = [&calls](const auto&)
    {
        ++calls;
        return 2.;
    };
    const auto native = std::make_shared<S::Meshes::OrthogonalCartesian3D>(
        S::Vec3D<S::ArrReal>{S::ArrReal{0, 1}, S::ArrReal{0, 1}, S::ArrReal{0, .5, 1}},
        S::Vec3D<bool>{false, false, true});
    Flow::Mesh::DistributionOptions distribution;
    distribution.allow_empty_partitions = true;
    const auto periodic = std::make_shared<Flow::Mesh>(native, distribution);
    const bool compatibility_before = periodic->has_materialized_indexer();
    double interior = 0, empty = periodic->num_owned_cells() == 0 ? 1. : 0.;
    for (std::size_t face_index = 0; face_index < periodic->num_faces(); ++face_index)
    {
        const auto face = static_cast<LO>(face_index);
        if (periodic->is_owned_face(face) && !periodic->is_geometry_exterior_face(face))
            interior += 1.;
    }
    // The unsupported connections really are logical interiors, not paired exterior faces.
    EXPECT_GT(f.sum(interior), 0.);
    EXPECT_EQ(f.sum(empty), std::max(0, periodic->owned_cell_map()->getComm()->getSize() - 2));
    EXPECT_ANY_THROW((void) F::LowMachFaceTransportAdapter(periodic, f.catalog, options, f.bindings()));
    EXPECT_EQ(calls, 0);
    EXPECT_EQ(periodic->geometry_identity(), native.get());
    EXPECT_EQ(periodic->has_materialized_indexer(), compatibility_before);
    // Rejection leaves a valid nonperiodic adapter usable with the same laws.
    F::LowMachFaceTransportAdapter ordinary(f.mesh, f.catalog, options, f.bindings());
    EXPECT_NO_THROW((void) ordinary.preview(f.context(), f.post_chemistry));
    EXPECT_GT(f.sum(calls), 0.);
}

TEST(LowMachFaceTransportTest, NetSourceCannotEraseFiniteStockAfterHugeDepletionAndSmallFaceCredit)
{
    F::LocalSourceAccumulator sums;
    sums.reset(1, 1, 1);
    sums.add_material(0, 0, 0, -1e20); // Chemistry exhausts the transported donor.
    sums.add_material(0, 0, 0, 1.);    // A later physical face stage credits one real mole.
    const auto packets = sums.finalize();
    EXPECT_DOUBLE_EQ(packets[0].species_moles[0][0], -1e20);
    EXPECT_THROW(F::validate_source_endpoint(1e20, packets[0].species_moles[0][0], 1.), std::invalid_argument);
    EXPECT_NO_THROW(F::validate_source_endpoint(1e20, -1e20, 0.)); // True complete disappearance.
    EXPECT_NO_THROW(F::validate_source_endpoint(2., -1., 1.));
    EXPECT_NO_THROW(F::validate_source_endpoint(0., 1., 1.));
}

TEST(LowMachFaceTransportTest, SourceReplayBoundUsesEndpointStockAndExactEmptyState)
{
    EXPECT_THROW(F::validate_source_endpoint(1., -1., 1e-100), std::invalid_argument);
    EXPECT_THROW(F::validate_source_endpoint(1., -1. + 1e-15, 0.), std::invalid_argument);
    EXPECT_THROW(F::validate_source_endpoint(1e20, -1e20, .001), std::invalid_argument);
    EXPECT_THROW(F::validate_source_endpoint(2., -.5, 1.), std::invalid_argument);
    EXPECT_THROW(F::validate_source_endpoint(0., -1., 0.), std::invalid_argument);
    EXPECT_NO_THROW(F::validate_source_endpoint(1., -.9, .1)); // Ordinary endpoint-relative representation error.
}

} // namespace
