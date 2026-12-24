/** @file testLowMachMultiphysicsQualification.cc
 *  @brief Phase 6 combined multiphysics qualification and v14 coupled portable restart oracles.
 */
#include "geometry/mesh/MultiRegionMesh.hh"
#include "solvers/LowMachEqmom.hh"
#include "solvers/ReactingMixtureCoupler.hh"
#include "solvers/ThermalStepParticipant.hh"
#include "solvers/details/LowMachCoupledRestartIo.hh"
#include "solvers/unitTests/CoupledRestartTestSupport.hh"
#include "solvers/unitTests/EqmomRestartChainFixture.hh"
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
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace SimpleFluid::Reacting
{
namespace
{
const auto environment = ::testing::AddGlobalTestEnvironment(new utils_test::KokkosEnvironment);

using Flow = LowMachMixtureSolver;
using Coupler = ReactingMixtureCoupler;
using Mesh = Flow::Mesh;
using Pack = Flow::Pack;
using LO = Pack::local_ordinal_type;
using Vector = Flow::Vector;
using Scheme = EqmomTransportScheme;
using HeightCoupling = MixtureVentedSurfaceOptions::HeightCoupling;
using Sum = detail::CompensatedSum<double>;
namespace QRestart = SimpleFluid::Testing::QbmmRestart;

constexpr std::size_t kLiquidPhase = 0;
constexpr std::size_t kGasPhase = 1;
constexpr SpeciesId kSolventId = 1;
constexpr SpeciesId kVaporId = 2;
constexpr SpeciesId kSolventIsomerId = 3;
constexpr char kFamilyName[] = "vapor_bubbles";
constexpr char kCapPatch[] = "zmax";
constexpr double kAmbient = 8.0;
constexpr double kInitT = 2.0;
constexpr double kGasCv = 2.0;
constexpr double kLiquidCp = 4.0;
constexpr double kEnergyRef = -0.125;
constexpr double kDt = 0.05;
constexpr ThermodynamicBounds kBounds{0.5, 16.0, 0.25, 128.0};

int world_ranks()
{
    return Tpetra::getDefaultComm()->getSize();
}

int world_rank()
{
    return Tpetra::getDefaultComm()->getRank();
}

template<class T> T total_sum(const Mesh& mesh, T local)
{
    T out{};
    Teuchos::reduceAll(*mesh.owned_cell_map()->getComm(), Teuchos::REDUCE_SUM, 1, &local, &out);
    return out;
}

Vector total_sum(const Mesh& mesh, Vector local)
{
    return {total_sum(mesh, local.x), total_sum(mesh, local.y), total_sum(mesh, local.z)};
}

std::shared_ptr<Mesh> make_vessel_mesh(ArrReal z_edges = {0.0, 0.5, 1.0, 1.5})
{
    const std::size_t ranks = static_cast<std::size_t>(world_ranks());
    Mesh::DistributionOptions dist;
    dist.allow_empty_partitions = true;
    dist.orthogonal_partitions = std::array<std::size_t, 3>{1, 1, ranks};
    return std::make_shared<Mesh>(std::make_shared<Mesh::Cartesian>(Vec3D<ArrReal>{
                                      ArrReal{0.0, 0.5, 1.0}, ArrReal{0.0, 0.5, 1.0}, std::move(z_edges)}),
        dist);
}

void record_mpi_properties(const Mesh& mesh)
{
    const int ranks = world_ranks();
    const int empty = total_sum(mesh, static_cast<int>(mesh.num_owned_cells() == 0));
    testing::Test::RecordProperty("actual_mpi_ranks", ranks);
    testing::Test::RecordProperty("empty_owners", empty);
}

/** Stateful wall thermal participant with optional lumped thermal capacity and v14 portable serializer. */
class WallHeatParticipant final : public ThermalStepParticipant<Pack>
{
public:
    struct Saved final : State
    {
        double wall_temperature = 3.2;
        double candidate_wall_temperature = 3.2;
        double time = 0.0;
        double dt = 0.0;
        double trial_outward_energy = 0.0;
        double committed_outward_energy = 0.0;
        int commits = 0;
        std::vector<double> guess;

        bool operator==(const Saved& other) const
        {
            return wall_temperature == other.wall_temperature &&
                   candidate_wall_temperature == other.candidate_wall_temperature && time == other.time &&
                   dt == other.dt && trial_outward_energy == other.trial_outward_energy &&
                   committed_outward_energy == other.committed_outward_energy && commits == other.commits &&
                   guess == other.guess;
        }
    };

    WallHeatParticipant(std::vector<std::string> patches, double wall_capacity_j_per_k, double h_w_per_m2k,
        double initial_wall_temperature, std::string serializer_id = "phase6-wall-heat-v1")
        : d_patches(std::move(patches)), d_wall_capacity(wall_capacity_j_per_k), d_h(h_w_per_m2k),
          d_serializer_id(std::move(serializer_id))
    {
        d_state.wall_temperature = initial_wall_temperature;
        d_state.candidate_wall_temperature = initial_wall_temperature;
    }

    std::string configuration_signature() const override
    {
        std::string sig =
            "phase6-wall:" + d_serializer_id + ":" + std::to_string(d_wall_capacity) + ":" + std::to_string(d_h);
        for (const auto& p : d_patches)
            sig += ":" + p;
        return sig;
    }

    SP<const State> capture_state() const override { return std::make_shared<const Saved>(d_state); }
    void restore_state(const State& state) override { d_state = dynamic_cast<const Saved&>(state); }

    void begin_substep(scalar_type time, scalar_type time_step) override
    {
        d_state.time = time;
        d_state.dt = time_step;
        d_state.candidate_wall_temperature = d_state.wall_temperature;
        d_state.trial_outward_energy = 0.0;
    }

    SP<const boundary_cache_type> preview_trial(SP<const mesh_type> mesh, const field_type& guess) override
    {
        const auto view = guess.owned_read_view();
        d_state.guess.resize(mesh->num_owned_cells());
        for (std::size_t c = 0; c < d_state.guess.size(); ++c)
            d_state.guess[c] = view(static_cast<LO>(c), 0);

        double local_area = 0.0;
        double local_weighted_T = 0.0;
        for (const auto& [id, batch] : mesh->boundary_batches())
        {
            const auto& name = mesh->boundary_batch_name(id);
            if (std::ranges::find(d_patches, name) == d_patches.end())
                continue;
            for (const LO face : batch.face_lids)
            {
                if (!mesh->is_owned_face(face) || !mesh->is_owned_cell(mesh->owner_cell(face)))
                    continue;
                const LO owner = mesh->owner_cell(face);
                const double area = mesh->face_area(face);
                local_area += area;
                local_weighted_T += area * view(owner, 0);
            }
        }
        std::array<double, 2> local{local_area, local_weighted_T}, global{};
        Teuchos::reduceAll(*mesh->owned_cell_map()->getComm(), Teuchos::REDUCE_SUM, 2, local.data(), global.data());
        const double total_area = global[0];
        const double Tf = total_area > 0.0 ? global[1] / total_area : d_state.wall_temperature;
        const double K = d_h * total_area;
        const double Tw_new = (d_wall_capacity > 0.0)
                                  ? (d_wall_capacity * d_state.wall_temperature + d_state.dt * K * Tf) /
                                        (d_wall_capacity + d_state.dt * K)
                                  : d_state.wall_temperature;
        d_state.candidate_wall_temperature = Tw_new;

        auto cache = std::make_shared<boundary_cache_type>();
        cache->mesh = mesh;
        double local_energy = 0.0;
        for (const auto& [id, batch] : mesh->boundary_batches())
        {
            const auto& name = mesh->boundary_batch_name(id);
            if (std::ranges::find(d_patches, name) == d_patches.end())
                continue;
            cache->value[id] = Arr<double>(batch.face_lids.size(), 0.0);
            for (std::size_t i = 0; i < batch.face_lids.size(); ++i)
            {
                const LO face = batch.face_lids[i];
                const double Tface = mesh->is_owned_face(face) ? view(mesh->owner_cell(face), 0) : Tf;
                const double q = d_h * (Tface - Tw_new);
                cache->value[id][i] = q;
                if (mesh->is_owned_face(face) && mesh->is_owned_cell(mesh->owner_cell(face)))
                    local_energy += d_state.dt * mesh->face_area(face) * q;
            }
        }
        Teuchos::reduceAll(
            *mesh->owned_cell_map()->getComm(), Teuchos::REDUCE_SUM, 1, &local_energy, &d_state.trial_outward_energy);
        return cache;
    }

    scalar_type residual(const field_type& solved) const override
    {
        double local = 0.0, global = 0.0;
        const auto view = solved.owned_read_view();
        for (std::size_t c = 0; c < d_state.guess.size(); ++c)
            local = std::max(local, std::abs(view(static_cast<LO>(c), 0) - d_state.guess[c]) / 1.0e-10);
        Teuchos::reduceAll(*solved.mesh().owned_cell_map()->getComm(), Teuchos::REDUCE_MAX, 1, &local, &global);
        return global;
    }

    void validate_commit() const override
    {
        if (!std::isfinite(d_state.candidate_wall_temperature))
            throw std::runtime_error("Nonfinite candidate wall temperature.");
    }

    void commit() noexcept override
    {
        d_state.wall_temperature = d_state.candidate_wall_temperature;
        d_state.committed_outward_energy += d_state.trial_outward_energy;
        ++d_state.commits;
    }

    VesselThermalPortableSerializer portable_serializer(std::optional<int> failure_rank, int failure_minimum_commits)
    {
        return VesselThermalPortableSerializer{d_serializer_id, 1,
            [this]() -> std::vector<std::byte>
            {
                std::vector<std::byte> buf(4 * sizeof(double) + sizeof(std::int64_t));
                const std::array<double, 4> vals{
                    d_state.wall_temperature, d_state.time, d_state.dt, d_state.committed_outward_energy};
                std::memcpy(buf.data(), vals.data(), 4 * sizeof(double));
                const auto commits = static_cast<std::int64_t>(d_state.commits);
                std::memcpy(buf.data() + 4 * sizeof(double), &commits, sizeof(std::int64_t));
                return buf;
            },
            [this, failure_rank, failure_minimum_commits](std::span<const std::byte> data)
            {
                if (data.size() != 4 * sizeof(double) + sizeof(std::int64_t))
                    throw std::invalid_argument("Invalid WallHeatParticipant portable snapshot length.");
                std::array<double, 4> vals{};
                std::memcpy(vals.data(), data.data(), 4 * sizeof(double));
                std::int64_t commits = 0;
                std::memcpy(&commits, data.data() + 4 * sizeof(double), sizeof(std::int64_t));
                d_state.wall_temperature = vals[0];
                d_state.candidate_wall_temperature = vals[0];
                d_state.time = vals[1];
                d_state.dt = vals[2];
                d_state.committed_outward_energy = vals[3];
                d_state.trial_outward_energy = 0.0;
                d_state.commits = static_cast<int>(commits);
                d_state.guess.clear();
                if (failure_rank == world_rank() && commits >= failure_minimum_commits)
                {
                    d_failing_restore_commits = d_state.commits;
                    throw std::runtime_error(
                        "Injected failure after installing the external thermal participant shard.");
                }
            }};
    }

    double wall_temperature() const noexcept { return d_state.wall_temperature; }
    double committed_outward_energy() const noexcept { return d_state.committed_outward_energy; }
    int commits() const noexcept { return d_state.commits; }
    std::optional<int> failing_restore_commits() const noexcept { return d_failing_restore_commits; }

private:
    std::vector<std::string> d_patches;
    double d_wall_capacity = 200.0;
    double d_h = 20.0;
    std::string d_serializer_id;
    Saved d_state;
    std::optional<int> d_failing_restore_commits;
};

struct CoupledSetupConfig
{
    Scheme eqmom_scheme = Scheme::RealizableLinearSSPRK2;
    bool enable_turbulence = true;
    TurbulenceModelType turbulence_model = TurbulenceModelType::SSTKOmegaSAS;
    bool sas_enabled = true;
    bool enable_vessel_thermal = true;
    bool attach_vessel_serializer = true;
    std::optional<int> vessel_restore_failure_rank;
    int vessel_restore_failure_minimum_commits = 0;
    std::string vessel_serializer_id = "phase6-wall-heat-v1";
    bool enable_source = true;
    bool bind_dormant_reaction = false;
    bool escape_eqmom = false;
    double slip_z = 0.0;
    bool use_supplied_drift = false;
    bool viscous_walls = true;
    double wall_h = 12.0;
    double initial_wall_t = 3.2;
    double wall_capacity = 200.0;
    bool seed_top_bubbles = false;
    double liquid_density = 8.0;
    std::string liquid_identity = "phase6-linear-liquid-viscous";
    std::string viscosity_identity = "phase6-const-viscosity";
    std::optional<double> turbulent_cp;
    std::string turbulent_cp_identity;
    std::uint64_t caloric_domain_revision = 0;
    bool beta_reduction_seed = false;
    std::optional<eqmom_restart_test::Chain> restart_chain;
    bool warm_heights = false;
    HeightCoupling height_coupling = HeightCoupling::Nested;
};

constexpr auto beta_reduction_seed_moments()
{
    // A reducible, ill-conditioned transport block from the annular inversion
    // oracle. The earlier three interior atoms now certify without projection
    // and would no longer make a distinguishable invalid archive mutation.
    std::array raw{33011299292402.633, 68232435193.444458, 142411971.34592256, 300115.60465205018, 638.52362507384703};
    for (auto& order : raw)
        order *= 0x1p-49;
    return raw;
}

struct CoupledSystem
{
    std::shared_ptr<Mesh> mesh;
    CoupledSetupConfig cfg;
    std::shared_ptr<const SpeciesCatalog> catalog;
    std::shared_ptr<const MixtureThermodynamics> liquid, gas;
    std::shared_ptr<const EqmomPopulationSchema> family;
    SP<WallHeatParticipant> participant;
    Flow::Options flow_opts;
    std::shared_ptr<Flow> flow;
    ReactingMixtureOptions react_opts;
    std::unique_ptr<Coupler> coupler;

    static CoupledSystem create(std::shared_ptr<Mesh> in_mesh, const CoupledSetupConfig& cfg)
    {
        CoupledSystem sys;
        sys.mesh = std::move(in_mesh);
        sys.cfg = cfg;
        std::vector<SpeciesDefinition> species{{kSolventId, "L", 1.0, {{"L", 1.0}}, {SpeciesPhase::Liquid}},
            {kVaporId, "V", 1.0, {{"V", 1.0}},
                {SpeciesPhase::Dissolved, SpeciesPhase::Dispersed, SpeciesPhase::Resolved}}};
        if (cfg.bind_dormant_reaction)
            species.push_back({kSolventIsomerId, "L-isomer", 1.0, {{"L", 1.0}}, {SpeciesPhase::Liquid}});
        const auto species_count = species.size();
        sys.catalog = std::make_shared<const SpeciesCatalog>(std::move(species));
        sys.gas = make_ideal_gas_mixture(sys.catalog,
            std::vector<IdealGasCaloricSpecies>(species_count, {kGasCv, kInitT, kEnergyRef}), kBounds,
            EnergyConvention::IncludesFormationEnergy, 1.0);
        sys.liquid = make_linear_compressible_mixture_liquid(sys.catalog, kBounds,
            [visc = cfg.viscous_walls, density = cfg.liquid_density](std::span<const double>)
            {
                return LinearCompressibleMixtureLiquid{
                    kInitT, kAmbient, density, kLiquidCp, 0.04, 1.0e-3, kEnergyRef, visc ? 0.04 : 0.0, 0.0};
            });

        Flow::Options& fo = sys.flow_opts;
        fo.minimum_pressure = 2.0;
        fo.maximum_pressure = 32.0;
        fo.linear.preconditioner = LinearPreconditioner::None;
        fo.linear.tolerance = 1.0e-12;
        fo.thermal_relative_tolerance = 1.0e-10;
        fo.conservation_relative_tolerance = 1.0e-10;
        fo.volume_relative_tolerance = 1.0e-10;
        fo.continuity_tolerance = 1.0e-10;
        fo.maximum_correctors = 40;
        fo.phase_roles = {{Flow::PhaseRole::BulkLiquid, "liquid_pool"}, {Flow::PhaseRole::DispersedGas, kFamilyName}};
        if (!cfg.liquid_identity.empty())
        {
            fo.qbmm_eos_law_identities.resize(fo.phase_roles.size());
            fo.qbmm_eos_law_identities[kLiquidPhase] = ThermalLawIdentity{
                cfg.liquid_identity + (cfg.viscous_walls ? "" : "-inviscid"), 1, sys.catalog->fingerprint()};
        }
        if (cfg.caloric_domain_revision > 0)
            fo.caloric_domain_provider =
                std::make_shared<const CaloricPressureDomainProvider>(CaloricPressureDomainProvider{
                    "phase6-test-domain", cfg.caloric_domain_revision, exact_caloric_pressure_domain});

        std::vector<EqmomSegmentSpec> segments{
            {0.125, 1.0, EqmomKernelKind::Beta, 2, 4, 0}, {1.0, 2.0, EqmomKernelKind::Beta, 2, 4, 1}};
        auto lower_boundary = EqmomLowerBoundaryPolicy::ClosedPhysicalMinimum;
        auto upper_boundary = EqmomUpperBoundaryPolicy::FiniteOutletRequired;
        EqmomClosureVersions closures;
        double mass_scale = 1.0;
        if (cfg.restart_chain)
        {
            segments = cfg.restart_chain->segments();
            closures = cfg.restart_chain->versions();
            upper_boundary = EqmomUpperBoundaryPolicy::Unbounded;
            mass_scale = eqmom_restart_test::mass_scale_kg;
        }
        else if (cfg.beta_reduction_seed)
        {
            segments[0].lower_mass_kg = 0.0;
            segments[0].coordinate = EqmomCoordinateKind::CubeRootPhysicalMass;
            lower_boundary = EqmomLowerBoundaryPolicy::OpenZero;
            closures.inversion = EqmomInversionVersion::StrictCentered;
            fo.eqmom_model.beta_reduction = EqmomBetaReductionPolicy::qualification();
        }
        std::vector<EqmomMassFraction> gas_fractions{{kSolventId, 0.0}, {kVaporId, 1.0}};
        if (cfg.bind_dormant_reaction)
            gas_fractions.push_back({kSolventIsomerId, 0.0});
        sys.family = std::make_shared<const EqmomPopulationSchema>(sys.catalog, sys.catalog->fingerprint(), kFamilyName,
            fo.phase_roles[kGasPhase], mass_scale, std::move(gas_fractions), std::move(segments), lower_boundary,
            upper_boundary, closures);
        fo.eqmom_families = {nullptr, sys.family};
        fo.eqmom_model.scheme = cfg.eqmom_scheme;
        fo.eqmom_model.use_supplied_drift = cfg.use_supplied_drift;
        if (cfg.eqmom_scheme == Scheme::KineticEuler && cfg.slip_z != 0.0 && !cfg.use_supplied_drift)
        {
            fo.eqmom_slip_laws = {nullptr,
                std::make_shared<const Flow::EqmomNativeSlipLaw>(Flow::EqmomNativeSlipLaw{"axial-rise-slip", 1,
                    sys.catalog->fingerprint(),
                    [vz = cfg.slip_z](const EqmomSlipSample&, const EqmomSolverCell&) { return Vector{0.0, 0.0, vz}; },
                    [bound = std::abs(cfg.slip_z) + 1.0](std::size_t, const Vector& v) { return bound * v.norm(); }})};
        }

        if (cfg.viscous_walls)
        {
            fo.wall_momentum.policy = Flow::WallMomentumPolicy::PhysicalViscousWalls;
            fo.mixture_dynamic_viscosity = [](auto, auto) { return 0.04; };
            if (!cfg.viscosity_identity.empty())
                fo.qbmm_mixture_viscosity_identity =
                    ThermalLawIdentity{cfg.viscosity_identity, 1, sys.catalog->fingerprint()};
            for (const auto* name : {"xmin", "xmax", "ymin", "ymax", "zmin"})
                fo.wall_momentum.patches[name] = {.condition = Flow::WallVelocityCondition::NoSlip};
            fo.wall_momentum.patches[kCapPatch] = {.condition = Flow::WallVelocityCondition::MovingFreeSurfaceCap};
        }

        if (cfg.enable_turbulence)
        {
            fo.turbulence.model = cfg.turbulence_model;
            fo.turbulence.wall_treatment =
                cfg.viscous_walls ? TurbulenceWallTreatmentType::ResolvedLowReSST : TurbulenceWallTreatmentType::None;
            if (!cfg.viscous_walls)
                fo.turbulence.initial_wall_distance = 0.25;
            fo.turbulence.initial_turbulent_kinetic_energy = 0.2;
            fo.turbulence.initial_specific_dissipation_rate = 1.5;
            fo.turbulence.sas.enabled = cfg.sas_enabled;
            fo.turbulence.include_isotropic_reynolds_stress = true;
            if (cfg.turbulent_cp)
            {
                fo.turbulence.mixture_specific_heat_capacity = [cp = *cfg.turbulent_cp](auto, auto) { return cp; };
                if (!cfg.turbulent_cp_identity.empty())
                    fo.turbulence.mixture_specific_heat_capacity_identity =
                        ThermalLawIdentity{cfg.turbulent_cp_identity, 1, sys.catalog->fingerprint()};
            }
            else
                fo.turbulence.declared_specific_heat_capacity = kLiquidCp;
        }
        else
        {
            fo.turbulence.model = TurbulenceModelType::Laminar;
        }

        sys.flow = std::make_shared<Flow>(sys.mesh, std::vector{sys.liquid, sys.gas}, fo);

        Flow::State state;
        state.thermodynamic_pressure = kAmbient;
        const std::size_t nc = sys.mesh->num_owned_cells();
        const double z_top_cell_min = 1.0;
        for (std::size_t c = 0; c < nc; ++c)
        {
            const LO lid = static_cast<LO>(c);
            const double vol = sys.mesh->cell_volume(lid);
            const auto pt = sys.mesh->cell_centroid(lid);
            const bool is_top = pt.z > z_top_cell_min;
            constexpr std::array<double, 2> bin_counts{0.0625, 0.015625};
            constexpr std::array<double, 2> bin_means{0.5625, 1.5};
            const double seeded_kg = bin_counts[0] * bin_means[0] + bin_counts[1] * bin_means[1];
            constexpr auto reduction_seed = beta_reduction_seed_moments();
            const bool seed_top = cfg.seed_top_bubbles && is_top;
            const double standard_moles = seed_top ? seeded_kg : 0.0;
            const double standard_count = seed_top ? bin_counts[0] + bin_counts[1] : 0.0;
            auto chain_seed =
                cfg.restart_chain ? std::optional{eqmom_restart_test::seed(*sys.family, vol)} : std::nullopt;
            const double gas_moles =
                chain_seed ? chain_seed->mass_kg() : (cfg.beta_reduction_seed ? reduction_seed[3] : standard_moles);
            const double bubble_count =
                chain_seed ? chain_seed->number : (cfg.beta_reduction_seed ? reduction_seed[0] : standard_count);
            const double vol_gas = gas_moles * kInitT / kAmbient;
            const double liquid_mass = (vol - vol_gas) * cfg.liquid_density;
            const double solute = 0.125;
            const double solvent = liquid_mass - solute;

            auto& cell = state.cells.emplace_back();
            cell.velocity = {0.06 * pt.z, 0.02 * (pt.x - 0.5), 0.0};
            if (cfg.use_supplied_drift)
                cell.drift_velocity = {Vector{}, Vector{0.0, 0.0, cfg.slip_z}};
            cell.mechanical_pressure = 0.0;
            cell.phases = {{sys.liquid, {solvent, solute}, kAmbient, liquid_mass * kEnergyRef, kInitT},
                {sys.gas, {0.0, gas_moles}, kAmbient, gas_moles * kEnergyRef, gas_moles > 0.0 ? kInitT : 0.0}};
            for (auto& phase : cell.phases)
                phase.moles.resize(species_count);

            EqmomExpandedMoments mom{std::vector<double>(sys.family->total_moment_width(), 0.0)};
            if (chain_seed)
                mom = std::move(chain_seed->moments);
            else if (cfg.beta_reduction_seed)
                std::ranges::copy(reduction_seed, mom.segment(*sys.family, 0).begin());
            else if (bubble_count > 0.0)
                for (std::size_t bin = 0; bin < bin_counts.size(); ++bin)
                {
                    const auto raw = mom.segment(*sys.family, bin);
                    for (std::size_t k = 0; k < raw.size(); ++k)
                        raw[k] = bin_counts[bin] / (1.0 + static_cast<double>(k));
                }
            cell.eqmom_shape = {
                std::nullopt, eqmom_pack_moments(*sys.family, bubble_count, cell.phases[kGasPhase].moles, mom)};
            cell.phase_numbers = {std::nullopt, bubble_count};
        }
        sys.flow->initialize(std::move(state));

        ReactingMixtureOptions& ro = sys.react_opts;
        std::vector<ReactionDefinition> reactions;
        if (cfg.bind_dormant_reaction)
            reactions.push_back({1, "solvent isomerization",
                {{kSolventId, SpeciesPhase::Liquid, -1., {}}, {kSolventIsomerId, SpeciesPhase::Liquid, 1., {}}}, 0.});
        ro.mechanism =
            std::make_shared<const ReactionMechanism>(sys.catalog, std::move(reactions), sys.gas->energy_convention());
        ro.phases = {{SpeciesPhase::Liquid, {}, {SpeciesPhase::Liquid, SpeciesPhase::Dissolved}},
            {SpeciesPhase::Dispersed, kFamilyName, {}}};
        if (cfg.bind_dormant_reaction)
            ro.phases[kLiquidPhase].species_phases.push_back(SpeciesPhase::Liquid);
        ro.liquid_phase = kLiquidPhase;
        ro.heat_phase = kLiquidPhase;
        ro.maximum_correctors = 30;
        ro.source_relative_tolerance = 1.0e-10;

        auto vent = std::make_shared<MixtureVentedSurfaceOptions>();
        vent->mesh = sys.mesh;
        vent->top_boundary = kCapPatch;
        vent->ambient_pressure = kAmbient;
        vent->vessel = {.bottom_elevation = 0.0, .top_elevation = 3.0, .cross_section_area = 1.0};
        vent->coupling.minimum_absolute_pressure = 2.0;
        vent->coupling.maximum_absolute_pressure = 32.0;
        vent->escape_eqmom = cfg.escape_eqmom;
        vent->warm_start_height_iterations = cfg.warm_heights;
        vent->height_coupling = cfg.height_coupling;
        vent->collect_height_timings = cfg.warm_heights || cfg.height_coupling == HeightCoupling::CoupledPicard;
        ro.vented_surface = std::move(vent);

        if (cfg.enable_source)
        {
            const auto fam = sys.family;
            const auto cat_fp = sys.catalog->fingerprint();
            auto make_eos_h = [cat_fp](const std::shared_ptr<const MixtureThermodynamics>& eos, std::string name)
            {
                return std::make_shared<PartialMolarEnthalpyLaw>(PartialMolarEnthalpyLaw{{std::move(name), 1, cat_fp},
                    eos->bounds(), [eos](double T, double p, std::span<const double> x) -> PartialMolarEnthalpyPoint
                    {
                        const auto pt = eos->evaluate(T, p, x);
                        const double rho2 = pt.density * pt.density;
                        const double dh_dt = pt.internal_energy_temperature - p * pt.density_temperature / rho2;
                        const double dh_dp =
                            pt.internal_energy_pressure + 1.0 / pt.density - p * pt.density_pressure / rho2;
                        return {std::vector<double>(x.size(), pt.enthalpy), std::vector<double>(x.size(), dh_dt),
                            std::vector<double>(x.size(), dh_dp)};
                    }});
            };
            auto dissolved_h = make_eos_h(sys.liquid, "phase6-dissolved-h");
            auto gas_h = make_eos_h(sys.gas, "phase6-gas-h");
            MixtureEqmomProvider eqp{.metadata = {"phase6-bubble-birth", 1, cat_fp},
                .evaluate = [fam](const MixtureEqmomContext& ctx) -> EqmomEventBatch
                {
                    EqmomEventBatch batch;
                    batch.family_fingerprint = fam->fingerprint();
                    batch.start_time_s = ctx.accepted_time;
                    batch.duration_s = ctx.time_step;
                    batch.bulk_volume_m3 = 1.0;
                    const double dissolved = ctx.material.amount(fam->catalog(), kVaporId, SpeciesPhase::Dissolved, {});
                    const double born_moles = std::min(0.01 * ctx.time_step, 0.25 * dissolved);
                    if (born_moles > 0.0)
                    {
                        const double rate = born_moles / std::max(ctx.time_step, 1.0e-12);
                        batch.birth_atoms.push_back(EqmomBirthAtom{.number_per_s = 0.5 * rate / 0.35,
                            .mass_kg = 0.35,
                            .counterpart = EqmomPhaseExchange::Dissolved});
                        batch.birth_atoms.push_back(EqmomBirthAtom{.number_per_s = 0.5 * rate / 0.65,
                            .mass_kg = 0.65,
                            .counterpart = EqmomPhaseExchange::Dissolved});
                    }
                    return batch;
                },
                .dissolved_enthalpy = dissolved_h,
                .gas_enthalpy = {nullptr, gas_h}};
            ro.eqmom_population = std::make_shared<const MixtureEqmomProvider>(std::move(eqp));
        }

        if (cfg.enable_vessel_thermal)
        {
            sys.participant =
                std::make_shared<WallHeatParticipant>(std::vector<std::string>{"xmin", "xmax", "ymin", "ymax", "zmin"},
                    cfg.wall_capacity, cfg.wall_h, cfg.initial_wall_t, cfg.vessel_serializer_id);
            auto vt = std::make_shared<MixtureVesselThermalOptions>();
            vt->participant = sys.participant;
            vt->recipient_phase = kLiquidPhase;
            vt->minimum_relaxation = 0.25;
            if (cfg.attach_vessel_serializer)
                vt->portable_serializer = sys.participant->portable_serializer(
                    cfg.vessel_restore_failure_rank, cfg.vessel_restore_failure_minimum_commits);
            ro.vessel_thermal = std::move(vt);
        }

        sys.coupler = std::make_unique<Coupler>(sys.flow, ro);
        return sys;
    }
};

struct GlobalLedger
{
    double mass = 0.0;
    double energy = 0.0;
    double count = 0.0;
    std::array<double, 2> species{};
    Vector momentum{};
    std::vector<double> moments;
};

GlobalLedger measure_ledger(const CoupledSystem& sys)
{
    GlobalLedger out;
    out.moments.resize(sys.family->total_moment_width(), 0.0);
    for (const auto& cell : sys.flow->state().cells)
    {
        double cmass = 0.0;
        for (const auto& ph : cell.phases)
        {
            out.energy += ph.internal_energy;
            for (std::size_t s = 0; s < 2; ++s)
            {
                out.species[s] += ph.moles[s];
                cmass += ph.moles[s];
            }
        }
        out.mass += cmass;
        out.momentum = out.momentum + cell.velocity * cmass;
        if (!cell.eqmom_kinetic_drift_momentum.empty() && cell.eqmom_kinetic_drift_momentum[kGasPhase])
            out.momentum = out.momentum + *cell.eqmom_kinetic_drift_momentum[kGasPhase];
        const double cnt = cell.phase_numbers[kGasPhase].value_or(0.0);
        out.count += cnt;
        const auto m =
            eqmom_unpack_moments(*sys.family, cnt, cell.phases[kGasPhase].moles, *cell.eqmom_shape[kGasPhase]);
        for (std::size_t k = 0; k < out.moments.size(); ++k)
            out.moments[k] += m.moments[k];
    }
    out.mass = total_sum(*sys.mesh, out.mass);
    out.energy = total_sum(*sys.mesh, out.energy);
    out.count = total_sum(*sys.mesh, out.count);
    for (double& s : out.species)
        s = total_sum(*sys.mesh, s);
    for (double& m : out.moments)
        m = total_sum(*sys.mesh, m);
    out.momentum = total_sum(*sys.mesh, out.momentum);
    return out;
}

void verify_step_closures(const CoupledSystem& sys, const GlobalLedger& before, const GlobalLedger& after,
    const Coupler::Diagnostics& diag, double wall_energy_before)
{
    const auto* esc = diag.flow.eqmom_escape.size() > kGasPhase && diag.flow.eqmom_escape[kGasPhase]
                          ? &*diag.flow.eqmom_escape[kGasPhase]
                          : nullptr;
    const double escaped_mass = esc ? esc->mass_kg : 0.0;
    const double escaped_energy = esc ? esc->internal_energy_J : 0.0;
    const double vessel_heat = diag.vessel_thermal ? diag.vessel_thermal->fluid_heat_added_j : 0.0;

    EXPECT_NEAR(after.mass + escaped_mass, before.mass, 1.0e-9 * before.mass);
    for (std::size_t s = 0; s < 2; ++s)
    {
        const double esc_s = esc ? esc->species_moles[s] : 0.0;
        EXPECT_NEAR(after.species[s] + esc_s, before.species[s], 1.0e-9 * before.mass);
    }
    EXPECT_NEAR(after.energy + escaped_energy,
        before.energy + diag.external_heat + vessel_heat + diag.flow.pressure_work,
        1.0e-8 * std::max(1.0, before.mass));
    if (diag.vessel_thermal)
    {
        EXPECT_DOUBLE_EQ(diag.vessel_thermal->fluid_heat_added_j, -diag.vessel_thermal->outward_energy_j);
        EXPECT_NEAR(sys.participant->committed_outward_energy() - wall_energy_before,
            diag.vessel_thermal->outward_energy_j, 1.0e-12);
    }
    const Vector escaped_mom = esc ? esc->physical_momentum : Vector{};
    const Vector turb_imp = diag.flow.turbulence ? diag.flow.turbulence->reynolds_stress_impulse : Vector{};
    const Vector total_imp =
        diag.flow.external_impulse + diag.flow.pressure_impulse + diag.flow.wall_viscous_impulse + turb_imp;
    for (std::size_t ax = 0; ax < 3; ++ax)
        EXPECT_NEAR(after.momentum.component(ax) - before.momentum.component(ax) + escaped_mom.component(ax),
            total_imp.component(ax), 1.0e-9 * before.mass);
}

void expect_exact_continuation_parity(
    const CoupledSystem& a, const Coupler::Diagnostics& da, const CoupledSystem& b, const Coupler::Diagnostics& db)
{
    const auto& sa = a.flow->state();
    const auto& sb = b.flow->state();
    EXPECT_DOUBLE_EQ(sa.time, sb.time);
    EXPECT_NEAR(sa.thermodynamic_pressure, sb.thermodynamic_pressure, 1.0e-12);
    ASSERT_EQ(sa.cells.size(), sb.cells.size());
    for (std::size_t c = 0; c < sa.cells.size(); ++c)
    {
        for (std::size_t ax = 0; ax < 3; ++ax)
            EXPECT_NEAR(sa.cells[c].velocity.component(ax), sb.cells[c].velocity.component(ax), 1.0e-11);
        EXPECT_NEAR(sa.cells[c].mechanical_pressure, sb.cells[c].mechanical_pressure, 1.0e-10);
        EXPECT_EQ(sa.cells[c].turbulent_kinetic_energy.has_value(), sb.cells[c].turbulent_kinetic_energy.has_value());
        if (sa.cells[c].turbulent_kinetic_energy)
        {
            EXPECT_NEAR(*sa.cells[c].turbulent_kinetic_energy, *sb.cells[c].turbulent_kinetic_energy, 1.0e-10);
            EXPECT_NEAR(*sa.cells[c].specific_dissipation_rate, *sb.cells[c].specific_dissipation_rate, 1.0e-10);
        }
        for (std::size_t p = 0; p < sa.cells[c].phases.size(); ++p)
        {
            EXPECT_NEAR(sa.cells[c].phases[p].internal_energy, sb.cells[c].phases[p].internal_energy, 1.0e-10);
            EXPECT_NEAR(sa.cells[c].phases[p].temperature, sb.cells[c].phases[p].temperature, 1.0e-11);
            for (std::size_t s = 0; s < sa.cells[c].phases[p].moles.size(); ++s)
                EXPECT_NEAR(sa.cells[c].phases[p].moles[s], sb.cells[c].phases[p].moles[s], 1.0e-12);
        }
        EXPECT_EQ(sa.cells[c].eqmom_shape, sb.cells[c].eqmom_shape);
    }

    ASSERT_EQ(da.vented_surface.has_value(), db.vented_surface.has_value());
    if (da.vented_surface)
    {
        EXPECT_NEAR(da.vented_surface->geometry_elevation, db.vented_surface->geometry_elevation, 1.0e-12);
        EXPECT_NEAR(da.vented_surface->surface.pool_level, db.vented_surface->surface.pool_level, 1.0e-12);
        EXPECT_EQ(da.vented_surface->surface.vented_gas_moles, db.vented_surface->surface.vented_gas_moles);
        ASSERT_EQ(da.vented_surface->receiver.size(), db.vented_surface->receiver.size());
        for (std::size_t p = 0; p < da.vented_surface->receiver.size(); ++p)
        {
            EXPECT_EQ(da.vented_surface->receiver[p].has_value(), db.vented_surface->receiver[p].has_value());
            if (da.vented_surface->receiver[p])
            {
                EXPECT_NEAR(da.vented_surface->receiver[p]->count, db.vented_surface->receiver[p]->count, 1.0e-12);
                EXPECT_NEAR(da.vented_surface->receiver[p]->mass_kg, db.vented_surface->receiver[p]->mass_kg, 1.0e-12);
                EXPECT_NEAR(da.vented_surface->receiver[p]->internal_energy_J,
                    db.vented_surface->receiver[p]->internal_energy_J, 1.0e-11);
            }
        }
    }
    ASSERT_EQ(da.vessel_thermal.has_value(), db.vessel_thermal.has_value());
    if (da.vessel_thermal)
    {
        EXPECT_NEAR(da.vessel_thermal->outward_energy_j, db.vessel_thermal->outward_energy_j, 1.0e-10);
        EXPECT_NEAR(a.participant->wall_temperature(), b.participant->wall_temperature(), 1.0e-11);
        EXPECT_NEAR(a.participant->committed_outward_energy(), b.participant->committed_outward_energy(), 1.0e-10);
        EXPECT_EQ(a.participant->commits(), b.participant->commits());
    }
    ASSERT_EQ(da.flow.turbulence.has_value(), db.flow.turbulence.has_value());
    if (da.flow.turbulence)
    {
        EXPECT_NEAR(da.flow.turbulence->min_k, db.flow.turbulence->min_k, 1.0e-10);
        EXPECT_NEAR(da.flow.turbulence->max_k, db.flow.turbulence->max_k, 1.0e-10);
        EXPECT_NEAR(da.flow.turbulence->min_omega, db.flow.turbulence->min_omega, 1.0e-10);
        EXPECT_NEAR(da.flow.turbulence->max_mu_t, db.flow.turbulence->max_mu_t, 1.0e-10);
        EXPECT_NEAR(da.flow.turbulence->sas.volume_integrated_source, db.flow.turbulence->sas.volume_integrated_source,
            1.0e-10);
    }
}

using coupled_restart_test::canonical_v14_body;

void expect_same_wire_image(std::span<const std::byte> expected, std::span<const std::byte> actual)
{
    ASSERT_EQ(actual.size(), expected.size());
    const auto mismatch = std::ranges::mismatch(expected, actual);
    if (mismatch.in1 != expected.end())
        ADD_FAILURE() << "First v14 shard difference at byte " << (mismatch.in1 - expected.begin()) << " on rank "
                      << world_rank() << ": expected " << std::to_integer<unsigned>(*mismatch.in1) << ", actual "
                      << std::to_integer<unsigned>(*mismatch.in2);
}

class LowMachMultiphysicsQualificationTest : public ::testing::Test
{
protected:
    void SetUp() override
    {
        if (const auto* expected = std::getenv("SIMPLEFLUID_PHASE6_RANKS"))
            ASSERT_EQ(world_ranks(), std::stoi(expected));
        else if (const auto* expected_v14 = std::getenv("SIMPLEFLUID_PHASE6_V14_RANKS"))
            ASSERT_EQ(world_ranks(), std::stoi(expected_v14));
    }
};

TEST_F(LowMachMultiphysicsQualificationTest, WarmHeightsCommitVesselHeatAndTurbulenceOnlyOnce)
{
    auto sys = CoupledSystem::create(make_vessel_mesh(), {.warm_heights = true});
    const auto before = measure_ledger(sys);
    const auto baseline = sys.coupler->serialize_coupled_restart();
    const auto initial_heat = sys.participant->committed_outward_energy();
    const auto trial = sys.coupler->preview(kDt);
    const auto& work = trial.diagnostics().vented_surface->height_timings;
    ASSERT_GT(work.size(), 1U);
    EXPECT_FALSE(work.front().warm_started);
    EXPECT_TRUE(work.back().warm_started);
    EXPECT_GT(work.back().fourier_correction_seconds, 0.);
    EXPECT_EQ(sys.participant->commits(), 0);
    EXPECT_EQ(sys.coupler->serialize_coupled_restart(), baseline);
    sys.coupler->commit(trial);
    const auto& accepted = sys.coupler->diagnostics();
    EXPECT_EQ(sys.participant->commits(), 1);
    EXPECT_GT(accepted.flow.turbulence->integrated_turbulent_fourier_exchange_j, 0.);
    EXPECT_EQ(accepted.flow.turbulence->wall_distance_epoch, accepted.flow.turbulence->geometry_epoch);
    verify_step_closures(sys, before, measure_ledger(sys), accepted, initial_heat);
}

TEST_F(LowMachMultiphysicsQualificationTest, CoupledPicardCommitsVesselHeatAndTurbulenceOnce)
{
    auto sys = CoupledSystem::create(make_vessel_mesh(), {.height_coupling = HeightCoupling::CoupledPicard});
    const auto before = measure_ledger(sys);
    const auto baseline = sys.coupler->serialize_coupled_restart();
    const auto epoch = sys.mesh->geometry_epoch();
    const auto initial_heat = sys.participant->committed_outward_energy();
    const auto trial = sys.coupler->preview(kDt);
    const auto& preview = trial.diagnostics();
    ASSERT_TRUE(preview.vented_surface);
    const auto& work = preview.vented_surface->height_timings;
    ASSERT_GT(work.size(), 1U);
    EXPECT_FALSE(work.front().warm_started);
    EXPECT_TRUE(work.back().warm_started);
    EXPECT_GE(work.back().source_evaluations, 2);
    EXPECT_EQ(preview.flow.gross_residual_evaluations.size(), static_cast<size_t>(work.back().source_evaluations));
    EXPECT_LE(preview.flow.maximum_event_residual, 1.);
    EXPECT_LE(preview.flow.maximum_transport_residual, 1.);
    ASSERT_TRUE(preview.vessel_thermal);
    EXPECT_LE(preview.vessel_thermal->maximum_residual, 1.);
    EXPECT_GT(preview.vessel_thermal->fluid_heat_added_j, 0.);
    EXPECT_EQ(sys.participant->commits(), 0);
    EXPECT_EQ(sys.mesh->geometry_epoch(), epoch);
    EXPECT_EQ(sys.coupler->serialize_coupled_restart(), baseline);

    sys.coupler->commit(trial);
    const auto& accepted = sys.coupler->diagnostics();
    EXPECT_EQ(sys.participant->commits(), 1);
    ASSERT_TRUE(accepted.flow.turbulence);
    EXPECT_GT(accepted.flow.turbulence->integrated_turbulent_fourier_exchange_j, 0.);
    EXPECT_EQ(accepted.flow.turbulence->wall_distance_epoch, sys.mesh->geometry_epoch());
    EXPECT_EQ(accepted.flow.turbulence->geometry_epoch, sys.mesh->geometry_epoch());
    verify_step_closures(sys, before, measure_ledger(sys), accepted, initial_heat);
}

TEST_F(LowMachMultiphysicsQualificationTest, TurbulentVentedHeatedSectionalEqmomOracle)
{
    auto mesh = make_vessel_mesh();
    record_mpi_properties(*mesh);

    CoupledSetupConfig cfg_sas{};
    cfg_sas.turbulence_model = TurbulenceModelType::SSTKOmegaSAS;
    cfg_sas.sas_enabled = true;
    auto sys_sas = CoupledSystem::create(mesh, cfg_sas);

    auto mesh_off = make_vessel_mesh();
    CoupledSetupConfig cfg_off = cfg_sas;
    cfg_off.sas_enabled = false;
    auto sys_off = CoupledSystem::create(mesh_off, cfg_off);

    auto mesh_sst = make_vessel_mesh();
    CoupledSetupConfig cfg_sst = cfg_sas;
    cfg_sst.turbulence_model = TurbulenceModelType::SSTKOmega;
    cfg_sst.sas_enabled = false;
    auto sys_sst = CoupledSystem::create(mesh_sst, cfg_sst);

    const double h0 = sys_sas.coupler->diagnostics().vented_surface->geometry_elevation;
    for (int step = 0; step < 2; ++step)
    {
        const auto before = measure_ledger(sys_sas);
        const double w_before = sys_sas.participant->committed_outward_energy();

        const auto d_sas = sys_sas.coupler->advance(kDt);
        const auto d_off = sys_off.coupler->advance(kDt);
        const auto d_sst = sys_sst.coupler->advance(kDt);

        const auto after = measure_ledger(sys_sas);
        verify_step_closures(sys_sas, before, after, d_sas, w_before);

        ASSERT_TRUE(d_sas.flow.turbulence.has_value());
        ASSERT_TRUE(d_sas.vessel_thermal.has_value());
        ASSERT_TRUE(d_sas.vented_surface.has_value());
        EXPECT_TRUE(d_sas.flow.turbulence->sas_active);
        EXPECT_TRUE(d_sas.flow.turbulence->sas.valid);
        EXPECT_GT(d_sas.vessel_thermal->fluid_heat_added_j, 0.0);
        EXPECT_GT(d_sas.vented_surface->geometry_elevation, h0);
        EXPECT_GT(d_sas.flow.turbulence->max_mu_t, 0.0);
        EXPECT_GT(d_sas.flow.turbulence->max_k_t, 0.0);
        EXPECT_GT(d_sas.flow.turbulence->integrated_turbulent_fourier_exchange_j, 0.0);
        EXPECT_EQ(d_sas.flow.turbulence->wall_distance_epoch, d_sas.flow.turbulence->geometry_epoch);

        // SAS toggled off matches SSTKOmega identically.
        ASSERT_TRUE(d_off.flow.turbulence.has_value());
        ASSERT_TRUE(d_sst.flow.turbulence.has_value());
        EXPECT_FALSE(d_off.flow.turbulence->sas_active);
        EXPECT_DOUBLE_EQ(d_off.flow.turbulence->max_k, d_sst.flow.turbulence->max_k);
        EXPECT_DOUBLE_EQ(d_off.flow.turbulence->max_omega, d_sst.flow.turbulence->max_omega);
        EXPECT_DOUBLE_EQ(d_off.vessel_thermal->outward_energy_j, d_sst.vessel_thermal->outward_energy_j);
    }
}

TEST_F(LowMachMultiphysicsQualificationTest, BubbleEscapeHeatedViscousVentedEqmomWithAblations)
{
    auto m_full = make_vessel_mesh();
    record_mpi_properties(*m_full);

    CoupledSetupConfig base{};
    base.eqmom_scheme = Scheme::KineticEuler;
    base.enable_turbulence = false;
    base.escape_eqmom = true;
    base.slip_z = 2.0;
    base.seed_top_bubbles = true;

    auto s_full = CoupledSystem::create(m_full, base);

    CoupledSetupConfig abl_no_src = base;
    abl_no_src.enable_source = false;
    auto s_no_src = CoupledSystem::create(make_vessel_mesh(), abl_no_src);

    CoupledSetupConfig abl_no_heat = base;
    abl_no_heat.enable_vessel_thermal = false;
    auto s_no_heat = CoupledSystem::create(make_vessel_mesh(), abl_no_heat);

    CoupledSetupConfig abl_no_esc = base;
    abl_no_esc.escape_eqmom = false;
    abl_no_esc.slip_z = 0.0;
    auto s_no_esc = CoupledSystem::create(make_vessel_mesh(), abl_no_esc);

    Coupler::Diagnostics d_full{}, d_no_src{}, d_no_heat{}, d_no_esc{};
    for (int step = 0; step < 2; ++step)
    {
        const auto l0 = measure_ledger(s_full);
        const double w0 = s_full.participant->committed_outward_energy();
        d_full = s_full.coupler->advance(kDt);
        const auto l1 = measure_ledger(s_full);
        verify_step_closures(s_full, l0, l1, d_full, w0);

        d_no_src = s_no_src.coupler->advance(kDt);
        d_no_heat = s_no_heat.coupler->advance(kDt);
        d_no_esc = s_no_esc.coupler->advance(kDt);
    }

    ASSERT_TRUE(d_full.vented_surface.has_value());
    ASSERT_TRUE(d_full.vented_surface->receiver[kGasPhase].has_value());
    EXPECT_GT(d_full.vented_surface->receiver[kGasPhase]->count, 0.0);
    EXPECT_GT(d_full.vented_surface->receiver[kGasPhase]->mass_kg, 0.0);
    EXPECT_GT(d_full.vessel_thermal->fluid_heat_added_j, 0.0);
    EXPECT_FALSE(d_full.flow.turbulence.has_value());

    // Ablations produce distinct physical outcomes as expected.
    EXPECT_LT(
        d_no_src.vented_surface->receiver[kGasPhase]->mass_kg, d_full.vented_surface->receiver[kGasPhase]->mass_kg);
    EXPECT_FALSE(d_no_heat.vessel_thermal.has_value());
    EXPECT_LT(d_no_heat.vented_surface->geometry_elevation, d_full.vented_surface->geometry_elevation);
    EXPECT_TRUE(d_no_esc.vented_surface->receiver.empty());
    EXPECT_GT(d_no_esc.vessel_thermal->fluid_heat_added_j, 0.0);
}

TEST_F(LowMachMultiphysicsQualificationTest, V14InitialImageRoundTripContinuesFromFirstInterval)
{
    CoupledSetupConfig cfg{};
    cfg.bind_dormant_reaction = true;
    auto uninterrupted = CoupledSystem::create(make_vessel_mesh(), cfg);
    auto resumed = CoupledSystem::create(make_vessel_mesh(), cfg);
    record_mpi_properties(*resumed.mesh);

    const auto initial = uninterrupted.coupler->serialize_coupled_restart();
    resumed.coupler->restore_coupled_restart(initial);
    const auto& diagnostics = resumed.coupler->diagnostics();
    EXPECT_EQ(diagnostics.correctors, 0);
    EXPECT_TRUE(diagnostics.reaction_extents.empty());
    EXPECT_TRUE(diagnostics.forward_reaction_extents.empty());
    EXPECT_TRUE(diagnostics.reverse_reaction_extents.empty());
    EXPECT_TRUE(diagnostics.population_births.empty());
    EXPECT_TRUE(diagnostics.population_deaths.empty());
    EXPECT_TRUE(diagnostics.population_number_changes.empty());
    EXPECT_FALSE(diagnostics.vessel_thermal);
    EXPECT_EQ(resumed.participant->commits(), 0);
    expect_same_wire_image(
        canonical_v14_body(initial), canonical_v14_body(resumed.coupler->serialize_coupled_restart()));

    (void) uninterrupted.coupler->advance(kDt);
    const auto first = resumed.coupler->advance(kDt);
    EXPECT_GT(first.correctors, 0);
    EXPECT_EQ(first.reaction_extents.size(), 1);
    EXPECT_EQ(first.population_births.size(), 2);
    expect_same_wire_image(canonical_v14_body(uninterrupted.coupler->serialize_coupled_restart()),
        canonical_v14_body(resumed.coupler->serialize_coupled_restart()));
}

TEST_F(LowMachMultiphysicsQualificationTest, V14PortableRestartContinuationAndNegativeControls)
{
    auto m_base = make_vessel_mesh();
    record_mpi_properties(*m_base);

    // Part A: Combined turbulent heated vented sectional-EQMOM continuation (uninterrupted vs Checkpoint vs v14).
    for (const bool kinetic_escape_mode : {false, true})
    {
        CoupledSetupConfig cfg{};
        if (kinetic_escape_mode)
        {
            cfg.eqmom_scheme = Scheme::KineticEuler;
            cfg.enable_turbulence = false;
            cfg.escape_eqmom = true;
            cfg.slip_z = 2.0;
            cfg.seed_top_bubbles = true;
        }
        else
        {
            cfg.eqmom_scheme = Scheme::RealizableLinearSSPRK2;
            cfg.enable_turbulence = true;
            cfg.turbulence_model = TurbulenceModelType::SSTKOmegaSAS;
            cfg.sas_enabled = true;
        }

        auto s_unint = CoupledSystem::create(make_vessel_mesh(), cfg);
        auto s_chk = CoupledSystem::create(make_vessel_mesh(), cfg);
        auto s_port = CoupledSystem::create(make_vessel_mesh(), cfg);

        (void) s_unint.coupler->advance(kDt);
        (void) s_chk.coupler->advance(kDt);
        const auto check_turbulence_epoch = [](const CoupledSystem& system)
        {
            const auto epoch = system.mesh->geometry_epoch();
            const auto& solver_diag = system.flow->diagnostics().turbulence;
            const auto& coupler_diag = system.coupler->diagnostics().flow.turbulence;
            ASSERT_TRUE(solver_diag);
            ASSERT_TRUE(coupler_diag);
            EXPECT_EQ(solver_diag->geometry_epoch, epoch);
            EXPECT_EQ(solver_diag->wall_distance_epoch, epoch);
            EXPECT_EQ(coupler_diag->geometry_epoch, epoch);
            EXPECT_EQ(coupler_diag->wall_distance_epoch, epoch);
        };
        if (cfg.enable_turbulence)
            check_turbulence_epoch(s_chk);

        const auto cp = s_chk.coupler->checkpoint();
        const auto v14_shard = s_unint.coupler->serialize_coupled_restart();

        // Mutate s_chk with an extra step then roll back to checkpoint.
        (void) s_chk.coupler->advance(kDt);
        s_chk.coupler->restore(cp);
        s_port.coupler->restore_coupled_restart(v14_shard);
        if (cfg.enable_turbulence)
        {
            check_turbulence_epoch(s_chk);
            check_turbulence_epoch(s_port);
        }

        const auto du = s_unint.coupler->advance(kDt);
        const auto dc = s_chk.coupler->advance(kDt);
        const auto dp = s_port.coupler->advance(kDt);

        expect_exact_continuation_parity(s_unint, du, s_chk, dc);
        expect_exact_continuation_parity(s_unint, du, s_port, dp);
    }

    // Part B: Collective negative controls (no state/geometry/participant mutation on rejection).
    CoupledSetupConfig base_cfg{};
    base_cfg.turbulence_model = TurbulenceModelType::SSTKOmegaSAS;
    base_cfg.sas_enabled = true;
    auto writer = CoupledSystem::create(make_vessel_mesh(), base_cfg);
    (void) writer.coupler->advance(kDt);
    const auto good_shard = writer.coupler->serialize_coupled_restart();

    // 1. Missing VesselThermalPortableSerializer rejects both serialize and restore.
    {
        CoupledSetupConfig no_ser = base_cfg;
        no_ser.attach_vessel_serializer = false;
        auto s_no_ser = CoupledSystem::create(make_vessel_mesh(), no_ser);
        (void) s_no_ser.coupler->advance(kDt);
        EXPECT_THROW((void) s_no_ser.coupler->serialize_coupled_restart(), std::exception);
        EXPECT_THROW(s_no_ser.coupler->restore_coupled_restart(good_shard), std::exception);
    }

    // 2. Tampered byte on rank 0 OR on empty-owner rank (e.g., last rank on 4-rank MPI) rejects before mutation.
    {
        auto s_recv = CoupledSystem::create(make_vessel_mesh(), base_cfg);
        const double t_before = s_recv.flow->state().time;
        const double w_before = s_recv.participant->wall_temperature();

        auto bad_rank0 = good_shard;
        if (world_rank() == 0)
            bad_rank0[bad_rank0.size() / 2] ^= std::byte{0x01};
        EXPECT_THROW(s_recv.coupler->restore_coupled_restart(bad_rank0), std::exception);
        EXPECT_DOUBLE_EQ(s_recv.flow->state().time, t_before);
        EXPECT_DOUBLE_EQ(s_recv.participant->wall_temperature(), w_before);

        auto bad_last_rank = good_shard;
        if (world_rank() == world_ranks() - 1)
            bad_last_rank[bad_last_rank.size() / 3] ^= std::byte{0x40};
        EXPECT_THROW(s_recv.coupler->restore_coupled_restart(bad_last_rank), std::exception);
        EXPECT_DOUBLE_EQ(s_recv.flow->state().time, t_before);
        EXPECT_DOUBLE_EQ(s_recv.participant->wall_temperature(), w_before);
    }

    // 3. Validate header identity after successful checksum verification.
    {
        namespace wire = coupled_restart_io;
        auto s_recv = CoupledSystem::create(make_vessel_mesh(), base_cfg);
        const auto& comm = *s_recv.mesh->owned_cell_map()->getComm();
        const auto body_end = good_shard.end() - 2 * wire::word_size;
        std::vector<std::byte> bad_magic(good_shard.begin(), body_end);
        bad_magic[0] ^= std::byte{0xff};
        QRestart::append_restart_checksums(comm, bad_magic);
        std::vector<std::byte> old_layout(good_shard.begin(), body_end);
        old_layout.erase(old_layout.begin() + 2 * wire::word_size, old_layout.begin() + 3 * wire::word_size);
        QRestart::append_restart_checksums(comm, old_layout);
        const auto baseline = s_recv.coupler->serialize_coupled_restart();
        const auto expect_header_rejection = [&](std::span<const std::byte> payload, std::string_view reason)
        {
            try
            {
                s_recv.coupler->restore_coupled_restart(payload);
                ADD_FAILURE() << "Accepted v14 shard with an invalid " << reason;
            }
            catch (const std::exception& error)
            {
                EXPECT_NE(std::string_view(error.what()).find(reason), std::string_view::npos);
            }
        };
        expect_header_rejection(bad_magic, "restart magic");
        expect_header_rejection(old_layout, "restart schema");
        expect_same_wire_image(baseline, s_recv.coupler->serialize_coupled_restart());
    }

    // 4. Mismatched turbulence model, wall policy, vented escape, serializer ID, or throwing host restore.
    {
        CoupledSetupConfig c_laminar = base_cfg;
        c_laminar.enable_turbulence = false;
        auto s_lam = CoupledSystem::create(make_vessel_mesh(), c_laminar);
        EXPECT_THROW(s_lam.coupler->restore_coupled_restart(good_shard), std::exception);

        CoupledSetupConfig c_inviscid = base_cfg;
        c_inviscid.viscous_walls = false;
        auto s_inv = CoupledSystem::create(make_vessel_mesh(), c_inviscid);
        EXPECT_THROW(s_inv.coupler->restore_coupled_restart(good_shard), std::exception);

        CoupledSetupConfig c_bad_ser = base_cfg;
        c_bad_ser.vessel_serializer_id = "other-host-v2";
        auto s_ser = CoupledSystem::create(make_vessel_mesh(), c_bad_ser);
        EXPECT_THROW(s_ser.coupler->restore_coupled_restart(good_shard), std::exception);

        // Give the receiver a different accepted moving frame, fluid state and wall inventory.
        CoupledSetupConfig c_throw_host = base_cfg;
        c_throw_host.vessel_restore_failure_rank = world_ranks() - 1;
        auto s_throw = CoupledSystem::create(make_vessel_mesh(), c_throw_host);
        (void) s_throw.coupler->advance(kDt);
        (void) writer.coupler->advance(kDt);
        const auto before = s_throw.coupler->serialize_coupled_restart();
        const auto candidate = writer.coupler->serialize_coupled_restart();
        const auto host_before = s_throw.participant->capture_state();
        const auto epoch_before = s_throw.mesh->geometry_epoch();
        EXPECT_NE(s_throw.coupler->diagnostics().vented_surface->geometry_elevation,
            writer.coupler->diagnostics().vented_surface->geometry_elevation);
        EXPECT_NE(s_throw.participant->wall_temperature(), writer.participant->wall_temperature());
        EXPECT_THROW(s_throw.coupler->restore_coupled_restart(candidate), std::exception);

        const auto observed = s_throw.participant->failing_restore_commits();
        EXPECT_EQ(observed, world_rank() == *c_throw_host.vessel_restore_failure_rank
                                ? std::optional<int>(writer.participant->commits())
                                : std::nullopt);
        EXPECT_EQ(s_throw.mesh->geometry_epoch(), epoch_before);
        const auto host_after = s_throw.participant->capture_state();
        EXPECT_EQ(dynamic_cast<const WallHeatParticipant::Saved&>(*host_before),
            dynamic_cast<const WallHeatParticipant::Saved&>(*host_after));
        expect_same_wire_image(before, s_throw.coupler->serialize_coupled_restart());

        (void) s_throw.coupler->advance(kDt);
        expect_same_wire_image(
            canonical_v14_body(candidate), canonical_v14_body(s_throw.coupler->serialize_coupled_restart()));
    }
}

CoupledSetupConfig restart_chain_config()
{
    CoupledSetupConfig cfg;
    cfg.restart_chain.emplace();
    cfg.enable_source = false;
    cfg.enable_turbulence = false;
    cfg.eqmom_scheme = Scheme::KineticEuler;
    cfg.escape_eqmom = true;
    cfg.slip_z = .25;
    return cfg;
}

TEST_F(LowMachMultiphysicsQualificationTest, NativeBeta1V14ContinuationAndLateRestoreRollback)
{
    const auto cfg = restart_chain_config();
    auto live = CoupledSystem::create(make_vessel_mesh(), cfg);
    auto resume_cfg = cfg;
    resume_cfg.vessel_restore_failure_rank = world_ranks() - 1;
    resume_cfg.vessel_restore_failure_minimum_commits = 2;
    auto resumed = CoupledSystem::create(make_vessel_mesh(), resume_cfg);
    record_mpi_properties(*live.mesh);
    ASSERT_EQ(live.family->total_moment_width(), 14u);
    ASSERT_EQ(live.family->extra_scalar_count(), 12u);
    const auto initial = measure_ledger(live);
    const auto check = [&](const GlobalLedger& before, const GlobalLedger& after, const Coupler::Diagnostics& diag,
                           double wall_energy_before)
    {
        verify_step_closures(live, before, after, diag, wall_energy_before);
        ASSERT_GT(diag.flow.eqmom_escape.size(), kGasPhase);
        ASSERT_TRUE(diag.flow.eqmom_escape[kGasPhase]);
        const auto& escaped = *diag.flow.eqmom_escape[kGasPhase];
        EXPECT_GT(escaped.mass_kg, 0.);
        EXPECT_GT(escaped.drift_momentum.z, 0.);
        ASSERT_EQ(escaped.moments.moments.size(), before.moments.size());
        for (std::size_t q = 0; q < before.moments.size(); ++q)
        {
            const double native = before.moments[q];
            EXPECT_GT(escaped.moments.moments[q], 0.);
            EXPECT_NEAR(after.moments[q] + escaped.moments.moments[q], native, 1e-10 * native);
        }
    };
    const auto d1 = live.coupler->advance(kDt);
    const auto after_first = measure_ledger(live);
    check(initial, after_first, d1, 0.);
    ASSERT_TRUE(d1.vented_surface);
    EXPECT_NE(d1.vented_surface->geometry_elevation, 1.5);
    const auto first = live.coupler->serialize_coupled_restart();
    const auto first_body = coupled_restart_test::decode_envelope(first).body;
    EXPECT_FALSE(std::ranges::search(first_body, live.family->canonical_bytes()).empty());
    resumed.coupler->restore_coupled_restart(first);
    expect_same_wire_image(canonical_v14_body(first), canonical_v14_body(resumed.coupler->serialize_coupled_restart()));

    const double wall_before = live.participant->committed_outward_energy();
    const auto uninterrupted = live.coupler->advance(kDt);
    check(after_first, measure_ledger(live), uninterrupted, wall_before);
    const auto second = live.coupler->serialize_coupled_restart();

    // The failing rank has already installed the host payload when it throws.
    // The complete accepted solver, geometry and thermal state must survive.
    const auto before = resumed.coupler->serialize_coupled_restart();
    const auto epoch = resumed.mesh->geometry_epoch();
    const auto host = resumed.participant->capture_state();
    EXPECT_THROW(resumed.coupler->restore_coupled_restart(second), std::exception);
    EXPECT_EQ(resumed.participant->failing_restore_commits(), world_rank() == *resume_cfg.vessel_restore_failure_rank
                                                                  ? std::optional{live.participant->commits()}
                                                                  : std::nullopt);
    EXPECT_EQ(resumed.mesh->geometry_epoch(), epoch);
    const auto restored_host = resumed.participant->capture_state();
    EXPECT_EQ(dynamic_cast<const WallHeatParticipant::Saved&>(*host),
        dynamic_cast<const WallHeatParticipant::Saved&>(*restored_host));
    expect_same_wire_image(before, resumed.coupler->serialize_coupled_restart());
    const auto continued = resumed.coupler->advance(kDt);
    expect_exact_continuation_parity(live, uninterrupted, resumed, continued);
    expect_same_wire_image(
        canonical_v14_body(second), canonical_v14_body(resumed.coupler->serialize_coupled_restart()));
}

TEST_F(LowMachMultiphysicsQualificationTest, V14RejectsNativeBeta1SchemaAndOmissionMismatches)
{
    namespace wire = coupled_restart_io;
    using eqmom_restart_test::Basis;
    auto cfg = restart_chain_config();
    auto native = CoupledSystem::create(make_vessel_mesh(), cfg);
    record_mpi_properties(*native.mesh);
    (void) native.coupler->advance(kDt);
    const auto native_archive = native.coupler->serialize_coupled_restart();
    cfg.restart_chain->basis = Basis::CubicBeta2;
    auto legacy = CoupledSystem::create(make_vessel_mesh(), cfg);
    const auto legacy_archive = legacy.coupler->serialize_coupled_restart();

    const auto reject = [&](const CoupledSystem& receiver, std::span<const std::byte> candidate,
                            std::string_view reason, std::string_view phase)
    {
        const auto before = receiver.coupler->serialize_coupled_restart();
        const auto epoch = receiver.mesh->geometry_epoch();
        try
        {
            receiver.coupler->restore_coupled_restart(candidate);
            ADD_FAILURE() << "Accepted an incompatible v14 archive.";
        }
        catch (const std::exception& error)
        {
            EXPECT_TRUE(
                std::string_view{error.what()}.contains(reason) || std::string_view{error.what()}.contains(phase))
                << error.what();
        }
        EXPECT_EQ(receiver.mesh->geometry_epoch(), epoch);
        expect_same_wire_image(before, receiver.coupler->serialize_coupled_restart());
    };
    constexpr auto schema_error = "configuration, schema, providers, or walls differ";
    constexpr auto schema_phase = "archive envelope preflight";
    reject(native, legacy_archive, schema_error, schema_phase);
    reject(legacy, native_archive, schema_error, schema_phase);

    cfg.restart_chain = eqmom_restart_test::Chain{.overlap_start = {.75, .8125, .75}};
    auto changed = CoupledSystem::create(make_vessel_mesh(), cfg);
    const auto changed_archive = changed.coupler->serialize_coupled_restart();
    reject(native, world_rank() == world_ranks() - 1 ? changed_archive : native_archive, schema_error, schema_phase);

    for (std::size_t field = 0; field < 3; ++field)
    {
        SCOPED_TRACE(field);
        const auto body = coupled_restart_test::decode_envelope(native_archive).body;
        std::vector<std::byte> invalid(body.begin(), body.end());
        bool found = false;
        if (world_rank() == 0 && !native.flow->state().cells.empty())
        {
            const auto& shape = *native.flow->state().cells.front().eqmom_shape[kGasPhase];
            wire::Writer packed;
            packed.double_vector(shape.extra_scalars);
            packed.word(shape.omitted_count_segment);
            packed.word(shape.omitted_mass_moment_segment);
            const auto row = std::ranges::search(invalid, packed.bytes);
            found = !row.empty();
            if (found)
            {
                // Mutate the width or one of the two omission words, with
                // correct local and image checksums.
                const auto word = field == 0 ? 0 : shape.extra_scalars.size() + field;
                wire::Writer damaged;
                damaged.word(field == 0 ? shape.extra_scalars.size() - 1 : native.family->segments().size());
                std::ranges::copy(damaged.bytes, row.begin() + word * wire::word_size);
            }
        }
        ASSERT_EQ(total_sum(*native.mesh, static_cast<int>(found)), 1);
        QRestart::append_restart_checksums(*native.mesh->owned_cell_map()->getComm(), invalid);
        reject(native, invalid, "compact shape dimensions or omission indices", "solver shard preflight");
    }

    cfg.restart_chain = eqmom_restart_test::Chain{.overlap_start = {1., 1., 1.}};
    auto hard_cubic = CoupledSystem::create(make_vessel_mesh(), cfg);
    cfg.restart_chain->basis = Basis::PhysicalBeta1;
    auto hard_physical = CoupledSystem::create(make_vessel_mesh(), cfg);
    EXPECT_EQ(hard_cubic.family->extra_scalar_count(), hard_physical.family->extra_scalar_count());
    EXPECT_EQ(
        hard_cubic.family->segments().front().lower_mass_kg, hard_physical.family->segments().front().lower_mass_kg);
    reject(hard_cubic, hard_physical.coupler->serialize_coupled_restart(), schema_error, schema_phase);
}

TEST_F(LowMachMultiphysicsQualificationTest, V14RejectsDifferentOpaquePhysicalProviders)
{
    CoupledSetupConfig cfg{};
    cfg.turbulent_cp = kLiquidCp;
    cfg.turbulent_cp_identity = "phase6-constant-cp";
    cfg.caloric_domain_revision = 1;
    auto writer = CoupledSystem::create(make_vessel_mesh(), cfg);
    record_mpi_properties(*writer.mesh);
    const auto shard = writer.coupler->serialize_coupled_restart();

    auto matching = CoupledSystem::create(make_vessel_mesh(), cfg);
    EXPECT_NO_THROW(matching.coupler->restore_coupled_restart(shard));

    auto other_liquid = cfg;
    other_liquid.liquid_density += 1.0;
    other_liquid.liquid_identity = "phase6-denser-liquid";
    auto other_cp = cfg;
    other_cp.turbulent_cp = kLiquidCp + 1.0;
    other_cp.turbulent_cp_identity = "phase6-higher-cp";
    auto other_domain_revision = cfg;
    ++other_domain_revision.caloric_domain_revision;
    for (const auto* receiver_cfg : {&other_liquid, &other_cp, &other_domain_revision})
    {
        auto receiver = CoupledSystem::create(make_vessel_mesh(), *receiver_cfg);
        const auto baseline = receiver.coupler->serialize_coupled_restart();
        EXPECT_THROW(receiver.coupler->restore_coupled_restart(shard), std::exception);
        EXPECT_EQ(receiver.coupler->serialize_coupled_restart(), baseline);
    }
}

TEST_F(LowMachMultiphysicsQualificationTest, V14RejectsUnidentifiedOpaquePhysicalProviders)
{
    CoupledSetupConfig cfg{};
    cfg.turbulent_cp = kLiquidCp;
    cfg.turbulent_cp_identity = "phase6-constant-cp";
    auto writer = CoupledSystem::create(make_vessel_mesh(), cfg);
    record_mpi_properties(*writer.mesh);
    const auto shard = writer.coupler->serialize_coupled_restart();

    for (const auto missing : {&CoupledSetupConfig::liquid_identity, &CoupledSetupConfig::viscosity_identity,
             &CoupledSetupConfig::turbulent_cp_identity})
    {
        auto unidentified = cfg;
        (unidentified.*missing).clear();
        auto receiver = CoupledSystem::create(make_vessel_mesh(), unidentified);
        EXPECT_THROW((void) receiver.coupler->serialize_coupled_restart(), std::exception);
        EXPECT_THROW(receiver.coupler->restore_coupled_restart(shard), std::exception);
        EXPECT_EQ(receiver.flow->state().time, 0.0);
        EXPECT_EQ(receiver.flow->state().revision, 0u);
    }
}

TEST_F(LowMachMultiphysicsQualificationTest, V14RequiresRealizableSectionalStockAndMatchingDrift)
{
    namespace wire = coupled_restart_io;
    CoupledSetupConfig cfg{};
    cfg.beta_reduction_seed = true;
    cfg.enable_source = false;
    cfg.enable_turbulence = false;
    cfg.eqmom_scheme = Scheme::KineticEuler;
    cfg.slip_z = 0.25;
    cfg.use_supplied_drift = true;
    auto system = CoupledSystem::create(make_vessel_mesh(), cfg);
    record_mpi_properties(*system.mesh);
    const auto baseline = system.coupler->serialize_coupled_restart();
    const auto epoch = system.mesh->geometry_epoch();

    enum class Mutation
    {
        ReducibleShape,
        WrongDrift,
        MissingDriftWidth
    };
    for (const auto mutation : {Mutation::ReducibleShape, Mutation::WrongDrift, Mutation::MissingDriftWidth})
    {
        auto invalid = baseline;
        auto body = std::span(invalid).first(invalid.size() - 2 * wire::word_size);
        bool found = false;
        if (world_rank() == 0 && !system.flow->state().cells.empty())
        {
            const auto& cell = system.flow->state().cells.front();
            const auto& shape = cell.eqmom_shape[kGasPhase].value();
            const auto& drift = cell.eqmom_kinetic_drift_momentum[kGasPhase].value();
            constexpr auto reduction_seed = beta_reduction_seed_moments();
            EqmomExpandedMoments raw{std::vector<double>(system.family->total_moment_width())};
            std::ranges::copy(reduction_seed, raw.segment(*system.family, 0).begin());
            const auto& moles = cell.phases[kGasPhase].moles;
            const auto count = cell.phase_numbers[kGasPhase].value();
            const auto unprojected = eqmom_pack_moments(*system.family, count, moles, raw);
            const auto stored_raw = eqmom_unpack_moments(*system.family, count, moles, unprojected);
            EXPECT_EQ(invert_eqmom_moments(*system.family, stored_raw).segments[0].status,
                EqmomInversionStatus::IllConditioned);
            EXPECT_NE(unprojected.extra_scalars, shape.extra_scalars);
            EXPECT_GT(drift.z, 0.0);

            const auto write_row = [](const EqmomCompactShapeState& compact, const Vector& momentum, std::size_t width)
            {
                wire::Writer row;
                row.double_vector(compact.extra_scalars);
                row.word(compact.omitted_count_segment);
                row.word(compact.omitted_mass_moment_segment);
                row.flag(true);
                row.vector(momentum);
                row.word(width);
                return row.bytes;
            };
            const auto width = cell.eqmom_kinetic_drift_momentum.size();
            const auto original_row = write_row(shape, drift, width);
            const auto match = std::ranges::search(body, original_row);
            found = !match.empty();
            if (found)
            {
                const auto damaged_row = write_row(mutation == Mutation::ReducibleShape ? unprojected : shape,
                    mutation == Mutation::WrongDrift ? drift * 2.0 : drift,
                    mutation == Mutation::MissingDriftWidth ? 0 : width);
                std::ranges::copy(damaged_row, match.begin());
            }
        }
        ASSERT_EQ(total_sum(*system.mesh, static_cast<int>(found)), 1);
        const auto local_checksum = wire::checksum(body);
        wire::Writer checksums;
        checksums.word(local_checksum);
        checksums.word(total_sum(*system.mesh, local_checksum));
        std::ranges::copy(checksums.bytes, invalid.begin() + body.size());

        try
        {
            system.coupler->restore_coupled_restart(invalid);
            ADD_FAILURE() << "Invalid EQMOM stock or drift was accepted.";
        }
        catch (const std::exception& error)
        {
            const char* reason = mutation == Mutation::ReducibleShape ? "not realizable" : "drift momentum";
            EXPECT_NE(std::string_view(error.what()).find(world_rank() == 0 ? reason : "solver shard preflight"),
                std::string_view::npos);
        }
        EXPECT_EQ(system.mesh->geometry_epoch(), epoch);
        EXPECT_EQ(system.coupler->serialize_coupled_restart(), baseline);
    }
    EXPECT_NO_THROW(system.coupler->restore_coupled_restart(baseline));
}

TEST_F(LowMachMultiphysicsQualificationTest, V14NegativeEddyViscosityRejectsWithoutPublishing)
{
    namespace wire = coupled_restart_io;
    CoupledSetupConfig config{};
    config.turbulence_model = TurbulenceModelType::SSTKOmegaSAS;
    config.sas_enabled = true;
    auto writer = CoupledSystem::create(make_vessel_mesh(), config);
    auto receiver = CoupledSystem::create(make_vessel_mesh(), config);
    record_mpi_properties(*receiver.mesh);
    (void) writer.coupler->advance(kDt);
    (void) writer.coupler->advance(kDt);
    (void) receiver.coupler->advance(kDt);
    const auto baseline = receiver.coupler->serialize_coupled_restart();
    const auto baseline_epoch = receiver.mesh->geometry_epoch();
    const auto baseline_height = receiver.coupler->diagnostics().vented_surface->geometry_elevation;
    EXPECT_NE(writer.coupler->diagnostics().vented_surface->geometry_elevation, baseline_height);

    auto invalid = writer.coupler->serialize_coupled_restart();
    auto body = std::span(invalid).first(invalid.size() - 2 * wire::word_size);
    bool found = true;
    if (world_rank() == 0)
    {
        wire::Reader envelope(body);
        envelope.expect_word(wire::coupled_magic, "Wrong v14 qualification shard magic.");
        envelope.expect_word(wire::coupled_version, "Wrong v14 qualification shard version.");
        envelope.expect_word(wire::coupled_schema, "Wrong v14 qualification shard schema.");
        (void) envelope.word(); // Capability flags.
        (void) envelope.blob(); // Uniform configuration.
        (void) envelope.word(); // Controller generation.
        (void) envelope.blob(); // Controller diagnostics.
        if (envelope.flag())
            (void) envelope.blob(); // Vented surface and receiver.
        if (envelope.flag())
            (void) envelope.blob(); // External participant.
        const auto archived_solver = envelope.blob();
        auto solver = body.subspan(archived_solver.data() - body.data(), archived_solver.size());
        const auto& diag = *writer.flow->diagnostics().turbulence;
        const auto& cells = diag.cells;
        wire::Writer turbulence;
        // The accepted snapshot has two normalized epochs before the vectors and SAS statistics after them.
        // The diagnostic copy places its statistics before the vectors.
        turbulence.word(0);
        turbulence.word(0);
        turbulence.double_vector(cells.k);
        turbulence.double_vector(cells.omega);
        turbulence.double_vector(cells.nu_t);
        const auto mu_offset = turbulence.bytes.size() + wire::word_size;
        turbulence.double_vector(cells.mu_t);
        turbulence.double_vector(cells.k_t);
        turbulence.double_vector(cells.wall_distance);
        turbulence.double_vector(cells.sas_Q_applied);
        turbulence.flag(diag.sas.valid);
        turbulence.number(diag.sas.active_cell_fraction);
        turbulence.number(diag.sas.cap_active_cell_fraction);
        turbulence.number(diag.sas.min_source);
        turbulence.number(diag.sas.max_source);
        turbulence.number(diag.sas.volume_mean_source);
        turbulence.number(diag.sas.volume_integrated_source);
        turbulence.number(diag.sas.active_volume_fraction);
        turbulence.number(diag.sas.cap_active_volume_fraction);
        const auto match = std::ranges::search(solver, turbulence.bytes);
        found = !cells.mu_t.empty() && !match.empty() &&
                std::ranges::search(std::ranges::subrange(std::next(match.begin()), solver.end()), turbulence.bytes)
                    .empty();
        if (found)
        {
            wire::Writer negative;
            negative.number(-1.0);
            std::ranges::copy(negative.bytes, match.begin() + mu_offset);
        }
    }
    ASSERT_EQ(total_sum(*receiver.mesh, int(found)), world_ranks());
    const auto local_checksum = wire::checksum(body);
    wire::Writer checksums;
    checksums.word(local_checksum);
    checksums.word(total_sum(*receiver.mesh, local_checksum));
    std::ranges::copy(checksums.bytes, invalid.begin() + body.size());

    try
    {
        receiver.coupler->restore_coupled_restart(invalid);
        ADD_FAILURE() << "A finite negative archived eddy viscosity was accepted.";
    }
    catch (const std::exception& error)
    {
        EXPECT_NE(std::string_view(error.what()).find(world_rank() == 0 ? "Candidate mu_t" : "Stage turbulence"),
            std::string_view::npos);
    }
    EXPECT_EQ(receiver.mesh->geometry_epoch(), baseline_epoch);
    EXPECT_EQ(receiver.coupler->diagnostics().vented_surface->geometry_elevation, baseline_height);
    EXPECT_EQ(receiver.coupler->serialize_coupled_restart(), baseline);
}

TEST_F(LowMachMultiphysicsQualificationTest, FreshProcessV14ContinuationMatchesUninterrupted)
{
    const char* write_prefix = std::getenv("SIMPLEFLUID_PHASE6_V14_WRITE");
    const char* read_prefix = std::getenv("SIMPLEFLUID_PHASE6_V14_READ");

    for (const bool kinetic_escape : {false, true})
    {
        SCOPED_TRACE(kinetic_escape ? "kinetic escape" : "SST-SAS");
        CoupledSetupConfig cfg{};
        if (kinetic_escape)
        {
            cfg.eqmom_scheme = Scheme::KineticEuler;
            cfg.enable_turbulence = false;
            cfg.escape_eqmom = true;
            cfg.slip_z = 2.0;
            cfg.seed_top_bubbles = true;
        }
        auto sys = CoupledSystem::create(make_vessel_mesh(), cfg);
        record_mpi_properties(*sys.mesh);
        const auto& comm = *sys.mesh->owned_cell_map()->getComm();
        const char* saved_stage = kinetic_escape ? ".v14.kinetic.saved" : ".v14.saved";
        const char* step2_stage = kinetic_escape ? ".v14.kinetic.step2" : ".v14.step2";

        if (read_prefix)
        {
            const auto saved = QRestart::read_restart(comm, read_prefix, saved_stage);
            const auto expected_step2 = QRestart::read_restart(comm, read_prefix, step2_stage);

            sys.coupler->restore_coupled_restart(saved);
            (void) sys.coupler->advance(kDt);
            expect_same_wire_image(
                canonical_v14_body(expected_step2), canonical_v14_body(sys.coupler->serialize_coupled_restart()));
        }
        else
        {
            (void) sys.coupler->advance(kDt);
            const auto saved = sys.coupler->serialize_coupled_restart();
            const auto d2 = sys.coupler->advance(kDt);
            const auto step2_shard = sys.coupler->serialize_coupled_restart();

            if (kinetic_escape)
            {
                const auto& receiver = d2.vented_surface->receiver;
                EXPECT_EQ(receiver.size(), 2);
                if (receiver.size() > kGasPhase && receiver[kGasPhase])
                    EXPECT_GT(receiver[kGasPhase]->count, 0.0);
                else
                    ADD_FAILURE() << "Kinetic restart fixture did not credit the receiver.";
                const bool has_drift = std::ranges::any_of(sys.flow->state().cells,
                    [](const auto& cell)
                    {
                        const auto& drift = cell.eqmom_kinetic_drift_momentum;
                        return drift.size() > kGasPhase && drift[kGasPhase] && drift[kGasPhase]->z != 0.0;
                    });
                EXPECT_GT(total_sum(*sys.mesh, int(has_drift)), 0);
            }
            else
            {
                EXPECT_TRUE(d2.flow.turbulence && d2.flow.turbulence->sas.valid);
                if (d2.flow.turbulence)
                {
                    EXPECT_EQ(d2.flow.turbulence->cells.wall_distance.size(), sys.mesh->num_owned_cells());
                    EXPECT_EQ(d2.flow.turbulence->cells.sas_Q_applied.size(), sys.mesh->num_owned_cells());
                }
            }

            if (write_prefix)
            {
                QRestart::write_restart(comm, write_prefix, saved_stage, saved);
                QRestart::write_restart(comm, write_prefix, step2_stage, step2_shard);
            }
            else
            {
                auto fresh = CoupledSystem::create(make_vessel_mesh(), cfg);
                fresh.coupler->restore_coupled_restart(saved);
                (void) fresh.coupler->advance(kDt);
                expect_same_wire_image(
                    canonical_v14_body(step2_shard), canonical_v14_body(fresh.coupler->serialize_coupled_restart()));
            }
        }
    }
}
} // namespace
} // namespace SimpleFluid::Reacting
