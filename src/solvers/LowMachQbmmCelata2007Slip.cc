#include "solvers/LowMachQbmmCelata2007Slip.hh"

#include "equations/CollectiveValidation.hh"
#include "equations/ReactingGasProperties.hh"
#include "solvers/details/LowMachQbmmCelata2007Slip.hh"
#include "solvers/details/LowMachQbmmLawInputs.hh"
#include "utils/details/Binary64Arithmetic.hh"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <stdexcept>

namespace SimpleFluid::Reacting
{
namespace
{
using Flow = LowMachMixtureSolver;
using LO = Flow::Pack::local_ordinal_type;
namespace binary64 = SimpleFluid::detail::binary64;
constexpr double pi = std::numbers::pi;

void require(bool condition, const char* message)
{
    if (!condition)
        throw std::invalid_argument(message);
}

bool positive(double value)
{
    return std::isfinite(value) && value > 0.;
}

bool finite(vec3<double> v)
{
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

double magnitude(vec3<double> v)
{
    return std::hypot(v.x, v.y, v.z);
}

void validate_liquid(const Celata2007QbmmLiquidProperties& liquid)
{
    if (const auto* value = std::get_if<double>(&liquid.mu_l))
        require(positive(*value), "Celata2007 needs positive finite liquid viscosity.");
    else
        require(bool(std::get<1>(liquid.mu_l)), "Celata2007 needs a liquid viscosity evaluator.");

    if (const auto* value = std::get_if<double>(&liquid.sigma))
        require(positive(*value), "Celata2007 needs positive finite surface tension.");
    else
    {
        const auto& law = std::get<1>(liquid.sigma);
        require(law && !law->identically_zero, "Celata2007 needs a positive surface-tension provider.");
    }
}

Celata2007SlipEvaluation evaluate_qbmm(const QbmmNodeSlipInput& input, const SpeciesCatalog& catalog,
    const Celata2007QbmmLiquidProperties& liquid, const Celata2007SlipOptions& options, double rho_g)
{
    require(positive(input.temperature_K), "Celata2007 QBMM needs positive finite gas temperature.");
    const double rho_l = celata2007_detail::liquid_density(input, catalog);
    const double mu_l =
        std::holds_alternative<double>(liquid.mu_l) ? std::get<double>(liquid.mu_l) : std::get<1>(liquid.mu_l)(input);
    const double sigma = std::holds_alternative<double>(liquid.sigma)
                             ? std::get<double>(liquid.sigma)
                             : std::get<1>(liquid.sigma)->evaluate(input.temperature_K).sigma_N_per_m;
    return celata2007_detail::evaluate(input.diameter_m * .5, rho_l, rho_g, mu_l, sigma, options);
}

bool impermeable(const EqmomMesh& mesh, LO face, std::string_view top_boundary)
{
    return mesh.is_geometry_exterior_face(face) &&
           (top_boundary.empty() || !mesh.is_boundary_face(face) ||
               mesh.boundary_batch_name(mesh.boundary_id(face)) != top_boundary);
}

bool exactly_tangent(vec3<double> area, vec3<double> velocity)
{
    if (area.dot(velocity) != 0.)
        return false;
    try
    {
        return qbmm_explicit_detail::projected_rate(0., area, velocity) == 0.;
    }
    catch (const std::invalid_argument&)
    {
        return false; // An unrepresentable nonzero wall-normal rate is not tangent.
    }
}
} // namespace

namespace celata2007_detail
{
double liquid_density(const QbmmNodeSlipInput& input, const SpeciesCatalog& catalog)
{
    const auto species = catalog.species();
    const auto& concentrations = input.carrier_liquid_concentration_mol_per_m3;
    require(input.catalog_fingerprint == catalog.fingerprint() && concentrations &&
                concentrations->size() == species.size(),
        "Celata2007 needs a physical carrier-liquid concentration row in the bound catalog.");
    binary64::Sum density;
    for (std::size_t s = 0; s < species.size(); ++s)
    {
        const double amount = (*concentrations)[s];
        require(std::isfinite(amount) && amount >= 0., "Celata2007 liquid concentration is invalid.");
        density.append(binary64::product_terms({amount, species[s].molarMass}));
    }
    require(positive(density.value()), "Celata2007 carrier-liquid density must be finite and positive.");
    return density.value();
}

double qbmm_atom_density(const QbmmNodeSlipInput& input)
{
    require(positive(input.mass_kg_per_bubble) && positive(input.diameter_m) && positive(input.count),
        "Celata2007 needs an occupied QMOM atom with finite positive mass, diameter and count.");
    int exponent = 0;
    const double diameter = input.diameter_m;
    const auto density =
        binary64::normalized_ratio({6., input.mass_kg_per_bubble}, {pi, diameter, diameter, diameter}, exponent);
    const double rho_g = binary64::checked_scale(density.value(), exponent);
    require(positive(rho_g), "Celata2007 QMOM atom density is unrepresentable.");
    if (const auto* node = input.capillary_node)
    {
        const double area = binary64::product({pi, diameter, diameter});
        require(positive(node->density_kg_per_m3) && positive(node->area_m2) &&
                    binary64::close(node->density_kg_per_m3, rho_g, qbmm_reconstruction_tolerance) &&
                    binary64::close(node->area_m2, area, qbmm_reconstruction_tolerance),
            "Celata2007 QMOM atom diameter conflicts with capillary geometry.");
    }
    return rho_g;
}

PhaseGeometry phase_geometry(const PhaseThermalState& phase, const SpeciesCatalog& catalog)
{
    require(phase.thermodynamics && phase.thermodynamics->catalog().fingerprint() == catalog.fingerprint() &&
                phase.moles.size() == catalog.species().size(),
        "Celata2007 phase EOS and catalog differ.");
    binary64::Sum mass, amount;
    for (std::size_t s = 0; s < phase.moles.size(); ++s)
    {
        const double moles = phase.moles[s];
        require(std::isfinite(moles) && moles >= 0., "Celata2007 phase stock is invalid.");
        amount += moles;
        mass.append(binary64::product_terms({moles, catalog.species()[s].molarMass}));
    }
    if (amount.value() == 0.)
        return {};
    require(positive(amount.value()) && positive(mass.value()), "Celata2007 phase inventory is unrepresentable.");
    std::vector<double> fraction;
    fraction.reserve(phase.moles.size());
    for (double moles : phase.moles)
        fraction.push_back(moles / amount.value());
    const auto point = phase.thermodynamics->evaluate(phase.temperature, phase.absolute_pressure, fraction);
    return {mass.value(), binary64::product({mass.value()}, point.density)};
}

void validate_options(const Celata2007SlipOptions& options)
{
    require(finite(options.gravity_m_per_s2) && std::isfinite(magnitude(options.gravity_m_per_s2)),
        "Celata2007 gravity must have finite components and magnitude.");
    require(options.gate == QbmmApplicabilityGate::ReportOnly || options.gate == QbmmApplicabilityGate::RejectOutside,
        "Celata2007 applicability gate is invalid.");
    require(options.max_iterations >= 1 && positive(options.relative_tolerance),
        "Celata2007 needs a positive iteration limit and finite positive relative tolerance.");
}

void validate_collective_options(
    const EqmomMesh& mesh, const Celata2007SlipOptions& options, Celata2007FamilyRadiusMode mode)
{
    collective_detail::collective_local_validation(mesh, "Celata2007 drift options",
        [&]
        {
            validate_options(options);
            require(mode == Celata2007FamilyRadiusMode::VolumeMean || mode == Celata2007FamilyRadiusMode::SauterMean,
                "Unknown Celata2007 family radius mode.");
        });
    for (std::size_t axis = 0; axis < 3; ++axis)
        collective_detail::require_uniform_value(mesh, options.gravity_m_per_s2.component(axis), "Celata2007 gravity");
    collective_detail::require_uniform_value(mesh, static_cast<int>(options.gate), "Celata2007 gate");
    collective_detail::require_uniform_value(mesh, options.max_iterations, "Celata2007 iteration limit");
    collective_detail::require_uniform_value(mesh, options.relative_tolerance, "Celata2007 relative tolerance");
    collective_detail::require_uniform_value(mesh, static_cast<int>(mode), "Celata2007 family radius mode");
}

Celata2007SlipEvaluation evaluate(
    double radius, double rho_l, double rho_g, double mu_l, double sigma, const Celata2007SlipOptions& options)
{
    validate_options(options);
    const double diameter = 2. * radius;
    require(positive(radius) && positive(diameter) && positive(rho_l) && std::isfinite(rho_g) && rho_g >= 0. &&
                rho_g < rho_l && positive(mu_l) && positive(sigma),
        "Celata2007 needs a finite positive sphere, lighter gas, positive viscosity and positive surface tension.");

    Celata2007SlipEvaluation evaluation{.radius = radius,
        .diameter = diameter,
        .rho_l = rho_l,
        .rho_g = rho_g,
        .mu_l = mu_l,
        .sigma = sigma,
        .occupied = true};
    const double g = magnitude(options.gravity_m_per_s2);
    if (g == 0.)
        return evaluation;

    const auto result = BubbleGasPhysics::celata2007_bubble_rise_velocity(
        radius, rho_l, rho_g, mu_l, sigma, g, options.max_iterations, options.relative_tolerance);
    require(result.converged && positive(result.velocity) && positive(result.reynolds) &&
                std::isfinite(result.eotvos) && result.eotvos >= 0. && positive(result.drag_coefficient) &&
                std::isfinite(result.residual),
        "Celata2007 terminal-velocity solve did not converge to a representable result.");
    require(options.gate == QbmmApplicabilityGate::ReportOnly || result.within_experimental_range,
        "Celata2007 terminal slip is outside the experimental diameter, Reynolds or Eotvos range.");

    evaluation.velocity = (options.gravity_m_per_s2 / g) * -result.velocity;
    evaluation.speed = result.velocity;
    evaluation.reynolds = result.reynolds;
    evaluation.eotvos = result.eotvos;
    evaluation.drag_coefficient = result.drag_coefficient;
    evaluation.within_experimental_range = result.within_experimental_range;
    return evaluation;
}

double family_radius(double volume, double area, double number, Celata2007FamilyRadiusMode mode)
{
    require(positive(volume) && positive(number), "Celata2007 occupied family needs finite positive volume and count.");
    if (mode == Celata2007FamilyRadiusMode::SauterMean)
    {
        require(positive(area), "Celata2007 Sauter radius needs finite positive interfacial area.");
        return binary64::product({3., volume}, area);
    }
    require(mode == Celata2007FamilyRadiusMode::VolumeMean, "Unknown Celata2007 family radius mode.");
    int exponent = 0;
    const auto cubic = binary64::normalized_ratio({3., volume}, {4. * pi, number}, exponent);
    const double radius = std::scalbn(std::cbrt(std::scalbn(cubic.value(), exponent % 3)), exponent / 3);
    require(positive(radius), "Celata2007 volume-mean radius is not representable.");
    return radius;
}

void validate_walls(const EqmomMesh& mesh, Celata2007WallPolicy policy, std::string_view top_boundary)
{
    const auto& comm = *mesh.owned_cell_map()->getComm();
    std::vector<int> name;
    collective_detail::collective_local_validation(mesh, "Celata2007 wall settings",
        [&]
        {
            require(policy == Celata2007WallPolicy::RawTerminalVelocity ||
                        policy == Celata2007WallPolicy::ZeroNormalAtImpermeableWalls,
                "Unknown Celata2007 wall policy.");
            require(top_boundary.size() <= static_cast<std::size_t>(std::numeric_limits<int>::max()),
                "Celata2007 cap name is too long.");
            name.assign(top_boundary.begin(), top_boundary.end());
        });
    collective_detail::require_uniform_value(mesh, static_cast<int>(policy), "Celata2007 wall policy");
    const auto length = static_cast<int>(name.size());
    collective_detail::require_uniform_value(mesh, length, "Celata2007 escape cap name length");
    if (length == 0)
        return;
    Teuchos::broadcast(comm, 0, length, name.data());
    int local = 0, global = 0;
    collective_detail::collective_local_validation(mesh, "Celata2007 escape cap selection",
        [&]
        {
            require(std::ranges::equal(name, top_boundary), "Celata2007 escape cap names differ across ranks.");
            for (std::size_t f = 0; f < mesh.num_owned_faces(); ++f)
            {
                const auto face = static_cast<LO>(f);
                if (mesh.is_geometry_exterior_face(face) && mesh.is_boundary_face(face) &&
                    mesh.boundary_batch_name(mesh.boundary_id(face)) == top_boundary)
                    local = 1;
            }
        });
    Teuchos::reduceAll(comm, Teuchos::REDUCE_MAX, 1, &local, &global);
    require(global == 1, "Celata2007 escape cap must name a physical exterior boundary.");
}

vec3<double> wall_drift(
    const EqmomMesh& mesh, LO cell, vec3<double> velocity, Celata2007WallPolicy policy, std::string_view top_boundary)
{
    if (policy == Celata2007WallPolicy::RawTerminalVelocity || velocity == vec3<double>{})
        return velocity;
    std::array<vec3<double>, 3> basis{};
    std::size_t rank = 0;
    bool tangent = true;
    for (const auto face : mesh.faces(cell))
    {
        if (!impermeable(mesh, face, top_boundary))
            continue;
        const auto area = mesh.face_area_vector(face);
        require(finite(area), "Celata2007 wall area must be finite.");
        tangent &= exactly_tangent(area, velocity);
        const double scale = std::max({std::abs(area.x), std::abs(area.y), std::abs(area.z)});
        if (scale == 0. || rank == basis.size())
            continue;
        auto normal = area / scale;
        for (std::size_t i = 0; i < rank; ++i)
            normal = normal - basis[i] * basis[i].dot(normal);
        const double length = magnitude(normal);
        if (length > 64. * binary64::epsilon)
            basis[rank++] = normal / length;
    }
    if (tangent)
        return velocity;
    for (std::size_t i = 0; i < rank; ++i)
        velocity = velocity - basis[i] * basis[i].dot(velocity);
    for (const auto face : mesh.faces(cell))
        if (impermeable(mesh, face, top_boundary) && !exactly_tangent(mesh.face_area_vector(face), velocity))
            return {}; // Oblique constraints may have no exactly representable projected tangent.
    return velocity;
}
} // namespace celata2007_detail

Celata2007SlipEvaluation evaluate_celata2007_slip(
    double radius, double rho_l, double rho_g, double mu_l, double sigma, const Celata2007SlipOptions& options)
{
    return celata2007_detail::evaluate(radius, rho_l, rho_g, mu_l, sigma, options);
}

Celata2007SlipEvaluation evaluate_celata2007_qbmm_node_slip(const QbmmNodeSlipInput& input,
    const SpeciesCatalog& catalog, const Celata2007QbmmLiquidProperties& liquid, const Celata2007SlipOptions& options)
{
    validate_liquid(liquid);
    return evaluate_qbmm(input, catalog, liquid, options, celata2007_detail::qbmm_atom_density(input));
}

std::shared_ptr<const QbmmNodeSlipLaw> make_celata2007_qbmm_node_slip_law(std::shared_ptr<const SpeciesCatalog> catalog,
    Celata2007QbmmLiquidProperties liquid, Celata2007SlipOptions options, std::string identity, std::uint64_t revision,
    bool bind_body_acceleration)
{
    require(bool(catalog), "Celata2007 QMOM node law requires a catalog.");
    celata2007_detail::validate_options(options);
    validate_liquid(liquid);
    const auto gate = magnitude(options.gravity_m_per_s2) == 0. ? QbmmApplicabilityGate::ReportOnly : options.gate;
    QbmmLawMetadata metadata{std::move(identity), revision, QbmmLawKind::NodeSlip,
        "Celata2007 terminal rise of a spherical atom in SI liquid properties", "m/s", gate, true,
        {{QbmmRangeVariable::DiameterM, .5e-3, 4.e-3, {}}}};
    validate_qbmm_law_metadata(metadata, catalog->species().size());
    const auto acceleration = bind_body_acceleration ? std::optional{options.gravity_m_per_s2} : std::nullopt;
    return std::make_shared<const QbmmNodeSlipLaw>(QbmmNodeSlipLaw{std::move(metadata),
        [catalog = std::move(catalog), liquid = std::move(liquid), options, acceleration](
            const QbmmNodeSlipInput& input)
        {
            require(!acceleration || input.body_acceleration_m_per_s2 == acceleration,
                "Celata2007 QMOM node input disagrees with its bound body acceleration.");
            const auto result = evaluate_celata2007_qbmm_node_slip(input, *catalog, liquid, options);
            return std::array{result.velocity.x, result.velocity.y, result.velocity.z};
        },
        acceleration});
}

Celata2007SlipEvaluation evaluate_celata2007_qbmm_family_slip(const Flow::CellState& cell, std::size_t phase,
    const Flow::Options& flow_options, double bulk_volume_m3, const Celata2007QbmmLiquidProperties& liquid,
    const Celata2007SlipOptions& options, Celata2007FamilyRadiusMode radius_mode)
{
    celata2007_detail::validate_options(options);
    validate_liquid(liquid);
    require(positive(bulk_volume_m3) && phase < cell.phases.size() &&
                flow_options.qbmm_families.size() == cell.phases.size() &&
                flow_options.phase_roles.size() == cell.phases.size() && flow_options.qbmm_families[phase] &&
                flow_options.phase_roles[phase].role == Flow::PhaseRole::DispersedGas &&
                phase < cell.phase_numbers.size() && cell.phase_numbers[phase] && phase < cell.qbmm_shape.size() &&
                cell.qbmm_shape[phase],
        "Celata2007 requires an EOS-indexed QMOM family and represented stocks.");
    require(
        radius_mode == Celata2007FamilyRadiusMode::VolumeMean || radius_mode == Celata2007FamilyRadiusMode::SauterMean,
        "Unknown Celata2007 family radius mode.");
    const auto& family = *flow_options.qbmm_families[phase];
    const auto& catalog = family.catalog();
    const auto view = qbmm_native_law_detail::kinetic_cell_view(family, cell, phase);
    const auto quad = invert_qbmm_moments(qbmm_cell_moments(family, view));
    require(quad.valid(), "Celata2007 QMOM family has unrealizable moments.");
    if (view.number == 0.)
        return {};

    const auto& donor = cell.phases[phase];
    require(donor.thermodynamics && donor.thermodynamics->kind() == EOSKind::Gas &&
                donor.thermodynamics->catalog().fingerprint() == catalog.fingerprint(),
        "Celata2007 dispersed family needs a gas EOS with the bound catalog.");
    std::optional<std::size_t> liquid_phase;
    binary64::Sum gas_volume;
    double phase_volume = 0.;
    const double phase_mass = binary64::product({family.scaled_mass(donor.moles), family.mass_scale_kg()});
    QbmmGeometryView geometry;
    for (std::size_t p = 0; p < cell.phases.size(); ++p)
    {
        const auto& physical = cell.phases[p];
        if (flow_options.phase_roles[p].role == Flow::PhaseRole::BulkLiquid)
        {
            require(!liquid_phase && physical.thermodynamics && physical.thermodynamics->kind() == EOSKind::Liquid,
                "Celata2007 QMOM needs one carrier-liquid EOS.");
            liquid_phase = p;
            continue;
        }
        double volume = 0.;
        if (qbmm_detail::active_capillary_family(flow_options, p))
        {
            require(p < cell.phase_numbers.size() && cell.phase_numbers[p] && p < cell.qbmm_shape.size() &&
                        cell.qbmm_shape[p] && physical.thermodynamics &&
                        physical.thermodynamics->catalog().fingerprint() == catalog.fingerprint(),
                "Celata2007 capillary family stocks or EOS are invalid.");
            const auto capillary = qbmm_native_law_detail::capillary_family(
                flow_options, cell, p, physical.temperature, physical.absolute_pressure);
            volume = capillary.total_volume_m3;
            if (p == phase)
                geometry = qbmm_geometry(capillary, bulk_volume_m3);
        }
        else
        {
            volume = celata2007_detail::phase_geometry(physical, catalog).volume;
            if (p == phase)
                geometry = qbmm_geometry(family, view, bulk_volume_m3, binary64::product({volume}, phase_mass));
        }
        gas_volume += volume;
        if (p == phase)
            phase_volume = volume;
    }
    require(liquid_phase.has_value(), "Celata2007 occupied QMOM family needs a carrier-liquid phase.");
    const auto& carrier = cell.phases[*liquid_phase];
    const auto physical_liquid = celata2007_detail::phase_geometry(carrier, catalog);
    const auto concentration = qbmm_phase_concentrations(carrier.moles, physical_liquid.volume);
    const auto gas_concentration = qbmm_phase_concentrations(donor.moles, phase_volume);
    const double radius = celata2007_detail::family_radius(phase_volume,
        radius_mode == Celata2007FamilyRadiusMode::SauterMean
            ? binary64::product({geometry.area_density, bulk_volume_m3})
            : 0.,
        view.number, radius_mode);
    const double rho_g = binary64::product({phase_mass}, phase_volume);
    require(concentration && gas_concentration, "Celata2007 needs occupied liquid and gas concentration bases.");
    const QbmmNodeSlipInput input{binary64::product({phase_mass}, view.number), 2. * radius, view.number,
        bulk_volume_m3, phase_volume, donor.absolute_pressure, donor.temperature, gas_volume.value() / bulk_volume_m3,
        geometry.number_density, geometry.area_density, *gas_concentration, std::span<const double>(*concentration),
        carrier.temperature, family.fingerprint(), catalog.fingerprint(), family.population(), {}};
    return evaluate_qbmm(input, catalog, liquid, options, rho_g);
}

std::vector<Celata2007SlipEvaluation> populate_celata2007_qbmm_family_drift(const Flow::Mesh& mesh, Flow::State& state,
    std::size_t phase, const Flow::Options& flow_options, const Celata2007QbmmLiquidProperties& liquid,
    const Celata2007SlipOptions& options, Celata2007FamilyRadiusMode radius_mode, Celata2007WallPolicy wall_policy)
{
    celata2007_detail::validate_walls(mesh, wall_policy, {});
    celata2007_detail::validate_collective_options(mesh, options, radius_mode);
    collective_detail::require_uniform_value(mesh, static_cast<unsigned long long>(phase), "Celata2007 QMOM phase");
    std::vector<Celata2007SlipEvaluation> diagnostics;
    std::vector<std::vector<Flow::Vector>> drift;
    collective_detail::collective_local_validation(mesh, "Celata2007 QMOM drift preparation",
        [&]
        {
            const auto execution = acquire_mesh_execution(mesh);
            validate_liquid(liquid);
            require(state.cells.size() == mesh.num_owned_cells() &&
                        flow_options.qbmm_model.velocity == QbmmModelOptions::Velocity::SuppliedPhaseSlip &&
                        phase < flow_options.qbmm_families.size() && flow_options.qbmm_families[phase],
                "Celata2007 QMOM population requires owned cells and a SuppliedPhaseSlip family.");
            diagnostics.reserve(state.cells.size());
            drift.reserve(state.cells.size());
            for (std::size_t c = 0; c < state.cells.size(); ++c)
            {
                const auto cell = static_cast<LO>(c);
                const auto& stock = state.cells[c];
                diagnostics.push_back(evaluate_celata2007_qbmm_family_slip(
                    stock, phase, flow_options, mesh.cell_volume(cell), liquid, options, radius_mode));
                auto row = stock.drift_velocity;
                require(row.empty() || row.size() == stock.phases.size(), "Celata2007 QMOM drift layout differs.");
                row.resize(stock.phases.size());
                row[phase] = celata2007_detail::wall_drift(mesh, cell, diagnostics.back().velocity, wall_policy, {});
                drift.push_back(std::move(row));
            }
        });
    for (std::size_t c = 0; c < drift.size(); ++c)
        state.cells[c].drift_velocity.swap(drift[c]);
    return diagnostics;
}
} // namespace SimpleFluid::Reacting
