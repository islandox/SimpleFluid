/** @file LowMachEqmomNativeFixtures.hh
 * @brief Closed sectional gas, soluble vapor and liquid for native Low-Mach source and transport tests.
 */
#pragma once

#include "solvers/LowMachEqmom.hh"
#include "solvers/ReactingMixtureCoupler.hh"
#include "solvers/unitTests/EqmomV3HandoffFixtures.hh"

#include <Teuchos_CommHelpers.hpp>
#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <functional>
#include <limits>
#include <memory>
#include <numbers>
#include <numeric>
#include <span>
#include <utility>
#include <vector>

namespace SimpleFluid::Reacting::native_eqmom_test
{
using Flow = LowMachMixtureSolver;
using Coupler = ReactingMixtureCoupler;
using Vector = Flow::Vector;
using LO = Flow::Pack::local_ordinal_type;
using Scheme = EqmomTransportScheme;
inline constexpr SpeciesId dissolved_species = 2;
inline constexpr std::size_t liquid_phase = 0, bubble_phase = 1, carrier_phase = 2;
inline constexpr double initial_pressure = 8., initial_temperature = 2., heat_capacity = 2., reference_energy = -.125;
inline constexpr double liquid_density = 16., tension = .125, dt = .125;
inline constexpr double infinity = std::numeric_limits<double>::infinity();
inline constexpr char family_name[] = "sectional vapor";
inline constexpr ThermodynamicBounds bounds{.25, 12., .125, 128.};
inline const std::array roles{Flow::PhaseRoleDescriptor{Flow::PhaseRole::BulkLiquid, "solution"},
    Flow::PhaseRoleDescriptor{Flow::PhaseRole::DispersedGas, family_name},
    Flow::PhaseRoleDescriptor{Flow::PhaseRole::BulkGas, "carrier"}};

inline int ranks()
{
    return Tpetra::getDefaultComm()->getSize();
}

template<class T> T sum(const Flow::Mesh& mesh, T value)
{
    T total{};
    Teuchos::reduceAll(*mesh.owned_cell_map()->getComm(), Teuchos::REDUCE_SUM, 1, &value, &total);
    return total;
}

inline std::shared_ptr<Flow::Mesh> grid(ArrReal z, ArrReal x = {0., 1.})
{
    Flow::Mesh::DistributionOptions partitions;
    partitions.allow_empty_partitions = true;
    partitions.orthogonal_partitions = std::array<std::size_t, 3>{1, 1, static_cast<std::size_t>(ranks())};
    return std::make_shared<Flow::Mesh>(
        std::make_shared<Flow::Mesh::Cartesian>(Vec3D<ArrReal>{std::move(x), ArrReal{0., 1.}, std::move(z)}),
        partitions);
}

inline EqmomSegmentSpec beta(double lower = .125, double upper = 1., std::uint32_t nodes = 2, std::uint32_t tag = 0)
{
    return {lower, upper, EqmomKernelKind::Beta, nodes, 4, tag};
}

inline EqmomSegmentSpec gamma(double lower = 1., std::uint32_t tag = 1)
{
    return {lower, infinity, EqmomKernelKind::ShiftedGamma, 2, 4, tag};
}

// Analytic ideal-gas sphere at specified temperature with p_g = p_l + 2*sigma/r.
inline double sphere_volume(double mass, double temperature, double pressure, double sigma)
{
    constexpr double factor = 4. * std::numbers::pi / 3.;
    const double rhs = mass * temperature / factor;
    double low = 0., high = std::cbrt(rhs / pressure);
    for (int i = 0; i < 64; ++i)
    {
        const double radius = std::midpoint(low, high);
        if (radius * radius * (pressure * radius + 2 * sigma) < rhs)
            low = radius;
        else
            high = radius;
    }
    const double r = std::midpoint(low, high);
    return factor * r * r * r;
}

struct Seed
{
    std::vector<QbmmAtom> bubbles; // Weight and mass in kg/bubble (schema mass scale is 1 kg).
    Vector velocity{}, drift{};
    double liquid_moles = 0, dissolved_moles = 0;
};

struct Problem
{
    std::shared_ptr<Flow::Mesh> mesh;
    std::shared_ptr<const SpeciesCatalog> catalog = std::make_shared<const SpeciesCatalog>(
        std::vector<SpeciesDefinition>{{1, "solvent", 1., {{"L", 1.}}, {SpeciesPhase::Liquid}},
            {dissolved_species, "vapor", 1., {{"V", 1.}}, {SpeciesPhase::Dissolved, SpeciesPhase::Dispersed}},
            {3, "carrier", 1., {{"G", 1.}}, {SpeciesPhase::Resolved}}});
    std::shared_ptr<const MixtureThermodynamics> gas = make_ideal_gas_mixture(catalog,
        std::vector<IdealGasCaloricSpecies>(3, {heat_capacity, initial_temperature, reference_energy}), bounds,
        EnergyConvention::IncludesFormationEnergy, 1.);
    std::shared_ptr<const MixtureThermodynamics> liquid = make_linear_compressible_mixture_liquid(catalog, bounds,
        [](std::span<const double>)
        {
            return LinearCompressibleMixtureLiquid{
                initial_temperature, initial_pressure, liquid_density, heat_capacity, 0., 0., reference_energy, 0., 0.};
        });
    std::shared_ptr<const EqmomPopulationSchema> family;
    std::shared_ptr<Flow> flow;
    std::shared_ptr<const SurfaceTensionLaw> surface;
    std::shared_ptr<const PartialMolarEnthalpyLaw> liquid_enthalpy, gas_enthalpy;
    Flow::Options options;
    Flow::State initial;
    EqmomSolverState standalone_initial;

    Problem(std::shared_ptr<Flow::Mesh> input, const std::function<Seed(Vector)>& seed,
        Scheme scheme = Scheme::NativeImplicit, bool supplied_drift = false, bool capillary = false,
        std::vector<EqmomSegmentSpec> segments = {beta(), gamma()},
        EqmomClosureVersions versions = eqmom_test::centered_versions, double mass_scale = 1.)
        : mesh(std::move(input))
    {
        const auto lower = segments.front().lower_mass_kg == 0. ? EqmomLowerBoundaryPolicy::OpenZero
                                                                : EqmomLowerBoundaryPolicy::ClosedPhysicalMinimum;
        const auto upper = std::isfinite(segments.back().upper_mass_kg) ? EqmomUpperBoundaryPolicy::FiniteOutletRequired
                                                                        : EqmomUpperBoundaryPolicy::Unbounded;
        family = std::make_shared<const EqmomPopulationSchema>(catalog, catalog->fingerprint(), family_name,
            roles[bubble_phase], mass_scale, std::vector<EqmomMassFraction>{{1, 0.}, {dissolved_species, 1.}, {3, 0.}},
            std::move(segments), lower, upper, versions);
        options.phase_roles.assign(roles.begin(), roles.end());
        options.eqmom_families = {nullptr, family, nullptr};
        options.eqmom_model.scheme = scheme;
        options.eqmom_model.use_supplied_drift = supplied_drift;
        options.minimum_pressure = 2.;
        options.maximum_pressure = 32.;
        options.linear.preconditioner = LinearPreconditioner::None;
        options.linear.tolerance = 1e-12;
        if (capillary)
        {
            surface = std::make_shared<const SurfaceTensionLaw>(
                make_constant_surface_tension_law(tension, "native-loop constant tension", 1, .25, 12.));
            options.eqmom_surface_tension_laws = {nullptr, surface, nullptr};
            options.eqmom_model.capillary_domain = {true, true};
        }
        liquid_enthalpy = partial_enthalpy(false);
        gas_enthalpy = partial_enthalpy(true);
        standalone_initial.binding = {family, gas, surface, options.eqmom_model.capillary_domain};
        initial.thermodynamic_pressure = initial_pressure;
        for (std::size_t c = 0; c < mesh->num_owned_cells(); ++c)
        {
            const auto cell = static_cast<LO>(c);
            const auto start = seed(mesh->cell_centroid(cell));
            double count = 0., mass = 0., bubble_volume = 0.;
            for (const auto [number, kg] : start.bubbles)
            {
                count += number;
                mass += number * kg;
                bubble_volume +=
                    number * sphere_volume(kg, initial_temperature, initial_pressure, capillary ? tension : 0.);
            }
            const double liquid_mass = start.liquid_moles + start.dissolved_moles;
            const double carrier_moles = (mesh->cell_volume(cell) - liquid_mass / liquid_density - bubble_volume) *
                                         initial_pressure / initial_temperature;
            EXPECT_GT(carrier_moles, 0.);
            auto& row = initial.cells.emplace_back();
            row.phases = {{liquid, {start.liquid_moles, start.dissolved_moles, 0.}, initial_pressure,
                              liquid_mass * reference_energy, liquid_mass == 0. ? 0. : initial_temperature},
                {gas, {0., mass, 0.}, initial_pressure, mass * reference_energy,
                    count == 0. ? 0. : initial_temperature},
                {gas, {0., 0., carrier_moles}, initial_pressure, carrier_moles * reference_energy,
                    initial_temperature}};
            row.phase_numbers = {std::nullopt, count, std::nullopt};
            auto pivots = start.bubbles;
            for (auto& pivot : pivots)
                pivot.mass_over_scale /= mass_scale;
            const auto shape = eqmom_migrate_mass_pivots(*family, count, row.phases[bubble_phase].moles, pivots);
            row.eqmom_shape = {std::nullopt, shape, std::nullopt};
            row.velocity = start.velocity;
            if (supplied_drift)
                row.drift_velocity = {Vector{}, start.drift, Vector{}};
            standalone_initial.cells.push_back({row.phases[bubble_phase].moles, count, mass * reference_energy, shape,
                bubble_volume, start.velocity, supplied_drift ? std::optional(start.drift) : std::nullopt,
                row.phases[bubble_phase].temperature, initial_pressure});
        }
    }

    std::shared_ptr<const PartialMolarEnthalpyLaw> partial_enthalpy(bool gas_phase) const
    {
        return std::make_shared<const PartialMolarEnthalpyLaw>(PartialMolarEnthalpyLaw{
            {gas_phase ? "ideal vapor enthalpy" : "incompressible solution enthalpy", 1, catalog->fingerprint()},
            bounds, [gas_phase](double t, double p, std::span<const double>)
            {
                const double enthalpy =
                    reference_energy + heat_capacity * (t - initial_temperature) + (gas_phase ? t : p / liquid_density);
                return PartialMolarEnthalpyPoint{std::vector(3, enthalpy),
                    std::vector(3, heat_capacity + (gas_phase ? 1. : 0.)),
                    std::vector(3, gas_phase ? 0. : 1. / liquid_density)};
            }});
    }

    void initialize()
    {
        flow = std::make_shared<Flow>(mesh, std::vector{liquid, gas, gas}, options);
        flow->initialize(initial);
    }

    void broaden_transport_seeds()
    {
        for (std::size_t c = 0; c < initial.cells.size(); ++c)
        {
            auto& stock = standalone_initial.cells[c];
            if (stock.number == 0.)
                continue;
            // Uniform Beta and shifted Gamma with local mean one and width 1/8 have the same kg and count
            // as the seed atoms. Both supports have five resolved raw orders for vacuum transport.
            EqmomExpandedMoments raw{std::vector<double>(family->total_moment_width())};
            auto first = raw.segment(*family, 0);
            auto second = raw.segment(*family, 1);
            double gamma_moment = .125;
            for (std::size_t k = 0; k < first.size(); ++k)
            {
                first[k] = .25 / (1. + k);
                second[k] = gamma_moment;
                gamma_moment *= 1. + .125 * k;
            }
            stock.shape = eqmom_pack_moments(*family, stock.number, stock.species_moles, raw);
            initial.cells[c].eqmom_shape[bubble_phase] = stock.shape;
        }
    }

    using Law = std::function<EqmomEventBatch(const MixtureEqmomContext&)>;
    ReactingMixtureOptions reacting(Law evaluate,
        MixtureEqmomProvider::EventExecution execution = MixtureEqmomProvider::EventExecution::OwnerOnly) const
    {
        ReactingMixtureOptions controls;
        controls.mechanism = std::make_shared<const ReactionMechanism>(
            catalog, std::vector<ReactionDefinition>{}, gas->energy_convention());
        controls.phases = {
            {SpeciesPhase::Liquid, {}, {SpeciesPhase::Liquid, SpeciesPhase::Dissolved, SpeciesPhase::Liquid}},
            {SpeciesPhase::Dispersed, family_name, {}}, {SpeciesPhase::Resolved, {}, {}}};
        controls.eqmom_population = std::make_shared<const MixtureEqmomProvider>(
            MixtureEqmomProvider{.metadata = {"native-loop events", 1, catalog->fingerprint()},
                .evaluate = std::move(evaluate),
                .dissolved_enthalpy = liquid_enthalpy,
                .gas_enthalpy = {nullptr, gas_enthalpy, nullptr},
                .event_execution = execution});
        return controls;
    }
};

inline constexpr double combined_coalescence = .125, combined_breakup = .0625, combined_birth_rate = .0625;
inline constexpr double combined_birth_mass = .5;

inline Problem combined_capillary_problem(std::shared_ptr<Flow::Mesh> mesh)
{
    auto segment = gamma(0.);
    segment.primary_nodes = 1;
    return Problem(std::move(mesh), [](Vector) { return Seed{{{.5, .5}}, {}, {}, .5, .25}; }, Scheme::NativeImplicit,
        false, true, {segment});
}

inline EqmomEventBatch combined_capillary_events(const MixtureEqmomContext& ctx)
{
    EqmomEventBatch batch;
    batch.coalescence.constant = combined_coalescence;
    batch.lower_outlet = EqmomPhaseExchange::Dissolved;
    batch.breakup =
        EqmomBreakupLaw{[](double, std::uint32_t) { return combined_breakup; }, {combined_breakup}, {}, {{.5, 1.}}};
    batch.film = EqmomImplicitFilm{dissolved_species, ctx.phase_volumes[liquid_phase],
        [](const EqmomSecondaryPoint& point, std::uint32_t)
        { return EqmomFilmValues{.03125, point.physical_mass_kg, 0.}; }};
    batch.birth_atoms.push_back({combined_birth_rate, combined_birth_mass, EqmomPhaseExchange::Dissolved});
    return batch;
}

} // namespace SimpleFluid::Reacting::native_eqmom_test
