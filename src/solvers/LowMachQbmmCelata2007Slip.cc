#include "solvers/LowMachQbmmCelata2007Slip.hh"

#include "equations/CollectiveValidation.hh"
#include "equations/details/Celata2007Slip.hh"
#include "solvers/details/LowMachQbmmCelata2007Slip.hh"
#include "solvers/details/LowMachQbmmLawInputs.hh"
#include "utils/details/Binary64Arithmetic.hh"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace SimpleFluid::Reacting
{
namespace
{
using Flow = LowMachMixtureSolver;
using LO = Flow::Pack::local_ordinal_type;
namespace binary64 = SimpleFluid::detail::binary64;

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

Celata2007SlipEvaluation evaluate_celata2007_qbmm_family_slip(const Flow::CellState& cell, std::size_t phase,
    const Flow::Options& flow_options, double bulk_volume_m3, const Celata2007QbmmLiquidProperties& liquid,
    const Celata2007SlipOptions& options, Celata2007FamilyRadiusMode radius_mode)
{
    celata2007_detail::validate_options(options);
    celata2007_detail::validate_liquid(liquid);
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
    return celata2007_detail::evaluate_qbmm(input, catalog, liquid, options, rho_g);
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
            celata2007_detail::validate_liquid(liquid);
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
