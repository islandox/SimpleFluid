#include "solvers/details/LowMachEqmomState.hh"

#include "FVM/ALEControlVolumeState.hh"
#include "MoM/details/EqmomCapillaryFamily.hh"
#include "MoM/quadratures/details/EqmomBetaReductionApply.hh"
#include "equations/CollectiveValidation.hh"
#include "equations/details/BoussinesqEqmomGeometry.hh"
#include "geometry/GeometryExecutionGuard.hh"
#include "solvers/details/LowMachQbmmArithmetic.hh"
#include "utils/CompensatedSum.hh"
#include "utils/Require.hh"
#include "utils/details/Binary64Arithmetic.hh"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numbers>
#include <numeric>
#include <stdexcept>

namespace SimpleFluid::Reacting::eqmom_transport_detail
{
namespace
{
using Sum = SimpleFluid::detail::CompensatedSum<double>;
constexpr double epsilon = std::numeric_limits<double>::epsilon();


SIMPLEFLUID_SOLVERS_LOCAL bool finite_vector(const Vector& u)
{
    return std::isfinite(u.x) && std::isfinite(u.y) && std::isfinite(u.z);
}

SIMPLEFLUID_SOLVERS_LOCAL void validate_binding(const EqmomTransportFieldState& fields)
{
    require(fields.schema && fields.gas && fields.gas->kind() == EOSKind::Gas &&
                fields.schema->catalog_fingerprint() == fields.gas->catalog().fingerprint(),
        "EQMOM transport requires a gas EOS bound to the family catalog.");
}

SIMPLEFLUID_SOLVERS_LOCAL void validate_native(const EqmomFamilyCellState& cell)
{
    require(std::isfinite(cell.internal_energy_J) && std::isfinite(cell.advected_material_volume_m3) &&
                cell.advected_material_volume_m3 >= 0 && finite_vector(cell.velocity) &&
                (!cell.drift_velocity || finite_vector(*cell.drift_velocity)) &&
                std::isfinite(cell.temperature_seed_K) && cell.temperature_seed_K >= 0 &&
                std::isfinite(cell.carrier_pressure_pa) && cell.carrier_pressure_pa > 0 &&
                std::isfinite(cell.prescribed_surface_tension_N_per_m) && cell.prescribed_surface_tension_N_per_m >= 0,
        "Invalid EQMOM native energy, work volume, velocity or thermodynamic seed.");
    require(cell.number > 0 || !(std::abs(cell.internal_energy_J) > 0),
        "An absent EQMOM family cannot carry internal energy.");
}

SIMPLEFLUID_SOLVERS_LOCAL std::vector<double> mole_fractions(const EqmomPopulationSchema& schema)
{
    Sum normalization;
    std::vector<double> fractions;
    for (std::size_t i = 0; i < schema.mass_fractions().size(); ++i)
    {
        const double y = schema.mass_fractions()[i];
        const double x = (y / schema.catalog().species()[i].molarMass) * schema.mixture_molar_mass_kg_per_mol();
        require(!(y > 0) || x > 0, "EQMOM transport mole fraction underflow.");
        fractions.push_back(x);
        normalization += x;
    }
    const double amount = normalization.value();
    require(std::isfinite(amount) && amount > 0, "Unrepresentable EQMOM transport composition.");
    for (auto& x : fractions)
        x /= amount;
    return fractions;
}

struct SIMPLEFLUID_SOLVERS_LOCAL CaloricPoint
{
    double temperature, energy, heat_capacity, volume;
    std::optional<EqmomCapillaryFamilyState> capillary;
    MixtureThermodynamicPoint ordinary;
};

SIMPLEFLUID_SOLVERS_LOCAL CaloricPoint energy_point(const EqmomTransportFieldState& fields,
    const std::optional<eqmom_thermal_detail::PreparedEqmomCapillaryFamily>& capillary, double pressure,
    std::span<const double> fractions, double mass, double temperature)
{
    if (capillary)
    {
        auto trial = capillary->evaluate(*fields.surface_tension, temperature, pressure, fields.branch, fields.domain);
        return {temperature, trial.total_internal_energy_J, trial.dtotal_internal_energy_dT, trial.total_volume_m3,
            std::move(trial), {}};
    }

    auto trial = fields.gas->evaluate(temperature, pressure, fractions);
    return {temperature, mass * trial.internal_energy, mass * trial.internal_energy_temperature, mass / trial.density,
        {}, std::move(trial)};
}

SIMPLEFLUID_SOLVERS_LOCAL CaloricPoint recover_temperature(const EqmomTransportFieldState& fields,
    const EqmomFamilyCellState& cell,
    const std::optional<eqmom_thermal_detail::PreparedEqmomCapillaryFamily>& capillary,
    std::span<const double> fractions, double mass)
{
    const auto& bounds = fields.gas->bounds();
    double lo = bounds.minimum_temperature, hi = bounds.maximum_temperature;
    if (fields.surface_tension)
    {
        lo = std::max(lo, fields.surface_tension->minimum_temperature_K);
        hi = std::min(hi, fields.surface_tension->maximum_temperature_K);
    }
    require(lo <= hi, "EQMOM transport has no common caloric temperature interval.");
    const double target = cell.internal_energy_J;
    auto evaluate = [&](double temperature)
    {
        auto p = energy_point(fields, capillary, cell.carrier_pressure_pa, fractions, mass, temperature);
        if (!(std::isfinite(p.energy) && std::isfinite(p.heat_capacity) && p.heat_capacity > 0 &&
                std::isfinite(p.volume) && p.volume > 0))
            throw std::domain_error("EQMOM transport EOS has no stable caloric state.");
        return p;
    };
    const auto resolved = [&](const CaloricPoint& p)
    {
        const double scale = std::max({std::abs(target), std::abs(p.energy), p.temperature * p.heat_capacity});
        return std::isfinite(scale) && std::abs(p.energy - target) <= 32 * epsilon * scale;
    };
    // Ordinary EOS bounds certify an energy bracket. A capillary pressure
    // branch can be feasible over only part of the temperature interval.
    std::optional<CaloricPoint> lower, upper;
    std::exception_ptr domain_failure;
    const auto sample = [&](double t) -> std::optional<CaloricPoint>
    {
        try
        {
            return evaluate(t);
        }
        catch (const std::domain_error&)
        {
            if (!fields.surface_tension)
                throw;
            domain_failure = std::current_exception();
            return std::nullopt;
        }
    };
    const double seed = cell.temperature_seed_K >= lo && cell.temperature_seed_K <= hi ? cell.temperature_seed_K
                                                                                       : std::midpoint(lo, hi);
    if (const auto guessed = sample(seed))
    {
        if (resolved(*guessed))
            return *guessed;
        if (guessed->energy < target)
            lower = guessed;
        else
            upper = guessed;
    }
    // Take EOS interval endpoints first, then locate a bracket if a
    // capillary endpoint is outside its declared internal pressure branch.
    for (unsigned i = 0; i <= 32 && (!lower || !upper); ++i)
    {
        const unsigned index = i == 0 ? 0 : i == 1 ? 32 : i - 1;
        const double t = std::lerp(lo, hi, static_cast<double>(index) / 32.);
        if (auto p = sample(t))
        {
            if (resolved(*p))
                return std::move(*p);
            if (p->energy < target && (!lower || t > lower->temperature))
                lower = std::move(p);
            else if (p->energy > target && (!upper || t < upper->temperature))
                upper = std::move(p);
        }
    }
    if (!(lower && upper && lower->temperature < upper->temperature))
    {
        if (!lower && !upper && domain_failure)
            std::rethrow_exception(domain_failure);
        throw std::domain_error("EQMOM transported gas energy is outside the admitted caloric bracket.");
    }

    for (unsigned i = 0; i < 80; ++i)
    {
        const auto& best = std::abs(lower->energy - target) < std::abs(upper->energy - target) ? *lower : *upper;
        const double newton = best.temperature - (best.energy - target) / best.heat_capacity;
        const double t = i % 2 == 0 && lower->temperature < newton && newton < upper->temperature
                             ? newton
                             : std::midpoint(lower->temperature, upper->temperature);
        if (!(lower->temperature < t && t < upper->temperature))
            break;
        auto p = evaluate(t);
        if (resolved(p))
            return p;
        if (p.energy < target)
            lower = std::move(p);
        else
            upper = std::move(p);
    }
    throw std::domain_error("EQMOM transported gas energy has no resolved caloric root.");
}

SIMPLEFLUID_SOLVERS_LOCAL void validate_schema_agreement(const Mesh& mesh, const EqmomTransportFieldState& fields)
{
    const auto bytes = fields.schema->canonical_bytes();
    const int n = checked_eqmom_count(bytes.size());
    collective_detail::require_uniform_value(mesh, n, "EQMOM canonical schema length");
    std::vector<int> root, local;
    collective_detail::collective_local_validation(mesh, "EQMOM schema comparison allocation",
        [&]
        {
            local.reserve(bytes.size());
            for (const auto byte : bytes)
                local.push_back(std::to_integer<int>(byte));
            root = local;
        });
    const auto& comm = *mesh.owned_cell_map()->getComm();
    Teuchos::broadcast(comm, 0, n, root.data());
    collective_detail::collective_local_validation(mesh, "EQMOM canonical schema comparison",
        [&] { require(local == root, "EQMOM ranks use different population schemas."); });
    collective_detail::require_uniform_value(
        mesh, static_cast<int>(static_cast<bool>(fields.surface_tension)), "EQMOM capillary configuration");
}

SIMPLEFLUID_SOLVERS_LOCAL void validate_carrier_halo(const Mesh& mesh, const Face& carrier)
{
    using Storage = Face::storage_type;
    std::optional<Storage> overlap;
    collective_detail::collective_local_validation(
        mesh, "EQMOM face validation storage", [&] { overlap.emplace(carrier.overlap_data().getMap()); });
    const Import import(carrier.owned_data().getMap(), carrier.overlap_data().getMap());
    overlap->doImport(carrier.owned_data(), import, Tpetra::REPLACE);
    collective_detail::collective_local_validation(mesh, "EQMOM canonical carrier halo",
        [&]
        {
            const auto supplied = carrier.local_read_view();
            const auto canonical = overlap->getLocalViewHost(Tpetra::Access::ReadOnly);
            for (std::size_t f = 0; f < mesh.num_faces(); ++f)
                require(supplied(f, 0) == canonical(f, 0), "EQMOM carrier field has stale ghost values.");
        });
}
SIMPLEFLUID_SOLVERS_LOCAL bool required_transport_face(const Mesh& mesh, LO face, LO owner, LO neighbor)
{
    const auto owned = [&](LO cell) { return cell >= 0 && static_cast<std::size_t>(cell) < mesh.num_owned_cells(); };
    return static_cast<std::size_t>(face) < mesh.num_owned_faces() || owned(owner) || owned(neighbor);
}

SIMPLEFLUID_SOLVERS_LOCAL void validate_eqmom_planar_topology(const Mesh& mesh, bool allow_cylindrical_azimuth)
{
    mesh.visit(
        [allow_cylindrical_azimuth](const auto& native)
        {
            if constexpr (requires { native.indexer().periodic_dimensions[0]; })
                for (std::size_t axis = 0; axis < 3; ++axis)
                    // An axial kinetic trial treats the full-ring seam as an ordinary
                    // two-donor face, with no periodic reconstruction stencil.
                    require(!native.indexer().periodic_dimensions[axis] ||
                            (std::same_as<std::remove_cvref_t<decltype(native)>, Mesh::Cylindrical> &&
                                allow_cylindrical_azimuth && axis == Mesh::Cylindrical::THETA),
                        "EQMOM planar transport requires closed native topology.");
            if constexpr (requires { native.indexer().axial_periodic; })
                require(!native.indexer().axial_periodic, "EQMOM planar transport requires closed axial topology.");
            if constexpr (std::same_as<std::remove_cvref_t<decltype(native)>, Mesh::MultiRegion>)
            {
                for (std::size_t r = 0; r < native.regions().size(); ++r)
                    require(
                        std::ranges::none_of(native.region_layout(r).periodic, [](bool periodic) { return periodic; }),
                        "EQMOM planar composite transport requires closed constituent topology.");
                for (const auto& interface : native.interfaces())
                    if (const auto* patch = std::get_if<Meshes::StructuredPatchInterface>(&interface))
                        require(
                            !patch->periodic_translation, "EQMOM planar composite transport requires closed seams.");
            }
        });
}
} // namespace

EqmomExpandedLayout::EqmomExpandedLayout(const EqmomPopulationSchema& schema)
    : species_count(schema.catalog().species().size()), total_moment_width(schema.total_moment_width()),
      internal_energy(species_count + total_moment_width), total_channels(internal_energy + 1),
      max_quadrature_points(schema.max_quadrature_points())
{
    require(total_channels > species_count && total_channels > total_moment_width,
        "EQMOM transport channel layout overflow.");
    (void) checked_eqmom_count(total_channels);
    for (std::size_t r = 0; r < schema.segments().size(); ++r)
        moment_offsets.push_back(schema.moment_offset(r));
    moment_offsets.push_back(total_moment_width);
}

namespace
{
void append_expanded_cell(
    const EqmomTransportFieldState& fields, const EqmomFamilyCellState& cell, std::vector<double>& values)
{
    validate_binding(fields);
    validate_native(cell);
    const auto expanded = eqmom_unpack_moments(*fields.schema, cell.number, cell.species_moles, cell.shape);
    require(invert_eqmom_moments(*fields.schema, expanded).valid(), "EQMOM native cell moments are unrealizable.");
    values.reserve(values.size() + cell.species_moles.size() + expanded.moments.size() + 1);
    values.insert(values.end(), cell.species_moles.begin(), cell.species_moles.end());
    values.insert(values.end(), expanded.moments.begin(), expanded.moments.end());
    values.push_back(cell.internal_energy_J);
}
} // namespace

std::vector<double> expand_eqmom_cell(const EqmomTransportFieldState& fields, const EqmomFamilyCellState& cell)
{
    std::vector<double> values;
    append_expanded_cell(fields, cell, values);
    return values;
}

namespace
{
EqmomRecoveredCell recover_expanded_cell(const EqmomTransportFieldState& fields, const EqmomFamilyCellState& cell,
    const EqmomExpandedMoments& expanded, const EqmomFamilyInversion& inversion)
{
    const auto& schema = *fields.schema;
    std::optional<eqmom_thermal_detail::PreparedEqmomCapillaryFamily> capillary;
    EqmomQuadratureRule ordinary;
    if (fields.surface_tension && cell.prescribed_surface_tension_N_per_m == 0)
        capillary.emplace(schema, cell.number, cell.species_moles, expanded, inversion, *fields.gas);
    else
        ordinary = build_eqmom_quadrature(schema, expanded, inversion);
    const auto& rule = capillary ? capillary->rule() : ordinary;
    const double mass = certify_eqmom_mass(schema, cell.species_moles, expanded.moments).native_kg;
    require(std::isfinite(mass) && mass > 0, "EQMOM transport donor mass is unrepresentable.");
    const auto fractions = capillary ? std::vector<double>{} : mole_fractions(schema);
    if (cell.prescribed_surface_tension_N_per_m > 0)
    {
        EqmomRecoveredCell result{cell.temperature_seed_K, 0.0, mass, {}};
        result.samples.reserve(rule.points.size());
        Sum volumes, energies;
        // This Boussinesq adapter supplies the carrier T. Its energy channel
        // is a passive conservative tracer across substeps and cannot reset T.
        const double specific_energy = cell.internal_energy_J / mass;
        bouss_eqmom_detail::visit_capillary_samples(rule, *fields.gas, fractions, cell.temperature_seed_K,
            cell.carrier_pressure_pa, cell.prescribed_surface_tension_N_per_m,
            [&](const auto& sample, const auto& node)
            {
                SimpleFluid::detail::binary64::append_product(volumes, sample.weight, node.volume_m3);
                SimpleFluid::detail::binary64::append_product(energies, sample.weight, node.internal_energy_J);
                result.samples.push_back({sample, node.radius_m, node.volume_m3, specific_energy * sample.physical_mass_kg,
                    node.absolute_pressure_pa, cell.temperature_seed_K});
            });
        result.volume_m3 = volumes.value();
        result.prescribed_eos_internal_energy_J = energies.value();
        require(std::isfinite(result.volume_m3) && result.volume_m3 > 0,
            "Prescribed-carrier EQMOM volume is unrepresentable.");
        return result;
    }
    auto thermal = recover_temperature(fields, cell, capillary, fractions, mass);
    EqmomRecoveredCell result{thermal.temperature, thermal.volume, mass, {}};
    result.samples.reserve(rule.points.size());
    if (thermal.capillary)
    {
        for (const auto& p : thermal.capillary->points)
            result.samples.push_back({p.sample, p.node.radius_m, p.node.volume_m3, p.node.internal_energy_J,
                p.node.absolute_pressure_pa, thermal.temperature});
    }
    else
    {
        for (const auto& p : rule.points)
        {
            const double volume = p.physical_mass_kg / thermal.ordinary.density;
            const double energy = p.physical_mass_kg * thermal.ordinary.internal_energy;
            require(std::isfinite(volume) && volume > 0 && std::isfinite(energy) &&
                        (std::abs(energy) > 0 || !(std::abs(thermal.ordinary.internal_energy) > 0)),
                "EQMOM transport sample energy or volume is unrepresentable.");
            constexpr double sphere_factor = (4. / 3.) * std::numbers::pi;
            result.samples.push_back({p, std::cbrt(volume) / std::cbrt(sphere_factor), volume, energy,
                cell.carrier_pressure_pa, thermal.temperature});
        }
    }
    return result;
}
} // namespace

EqmomRecoveredCell recover_eqmom_cell(const EqmomTransportFieldState& fields, const EqmomFamilyCellState& cell)
{
    validate_binding(fields);
    validate_native(cell);
    const auto& schema = *fields.schema;
    const auto expanded = eqmom_unpack_moments(schema, cell.number, cell.species_moles, cell.shape);
    if (!(cell.number > 0))
        return {};
    return recover_expanded_cell(fields, cell, expanded, invert_eqmom_moments(schema, expanded));
}

EqmomFamilyCellState commit_eqmom_cell(const EqmomTransportFieldState& fields, const EqmomFamilyCellState& reference,
    std::span<const double> expanded, double work_volume, const EqmomBetaReductionPolicy* beta_reduction,
    std::span<Sum> reduction_changes, double* recovered_volume_m3)
{
    validate_binding(fields);
    const auto& schema = *fields.schema;
    const EqmomExpandedLayout layout(schema);
    require(expanded.size() == layout.total_channels && std::isfinite(work_volume) && work_volume >= 0,
        "Invalid EQMOM candidate channel layout or negative work volume.");
    (void) certify_eqmom_channels(schema, layout, expanded);
    EqmomFamilyCellState result = reference;
    result.species_moles.assign(expanded.begin(), expanded.begin() + layout.species_count);
    const auto moment_slice = expanded.subspan(layout.species_count, layout.total_moment_width);
    const EqmomExpandedMoments moments{{moment_slice.begin(), moment_slice.end()}};
    Sum count;
    for (std::size_t r = 0; r < schema.segments().size(); ++r)
        count += expanded[layout.moment(r, 0)];
    result.number = count.value();
    result.internal_energy_J = expanded[layout.internal_energy];
    result.advected_material_volume_m3 = work_volume;
    result.shape = eqmom_pack_moments(schema, result.number, result.species_moles, moments);
    // The canonical encoding performs its own segmentwise round-trip check.
    // Recover the represented cell to certify the caloric and capillary domains.
    const auto recovered = [&]
    {
        if (!beta_reduction || !(result.number > 0))
            return recover_eqmom_cell(fields, result);
        validate_native(result);
        auto canonical = eqmom_unpack_moments(schema, result.number, result.species_moles, result.shape);
        auto inversion = invert_eqmom_moments(schema, canonical);
        if (!inversion.valid())
        {
            const auto transported = canonical;
            if (eqmom_reduction_detail::apply(schema, result.number, result.species_moles, *beta_reduction,
                    canonical, result.shape, &inversion))
            {
                require(reduction_changes.size() == layout.total_channels,
                    "EQMOM shape reduction requires a matching transport budget.");
                for (std::size_t r = 0; r < schema.segments().size(); ++r)
                {
                    const auto& spec = schema.segments()[r];
                    const auto before = transported.segment(schema, r);
                    const auto after = canonical.segment(schema, r);
                    for (std::size_t k = 0; k < before.size(); ++k)
                        if (before[k] != after[k])
                        {
                            require(spec.kernel == EqmomKernelKind::Beta && spec.primary_nodes == 2 &&
                                        spec.coordinate == EqmomCoordinateKind::CubeRootPhysicalMass &&
                                        std::isfinite(spec.upper_mass_kg) && k >= 2 && k <= 4,
                                "EQMOM transport reduction changed a protected moment.");
                            auto& change = reduction_changes[layout.moment(r, k)];
                            change += after[k];
                            change += -before[k];
                        }
                }
                inversion = invert_eqmom_moments(schema, canonical);
            }
        }
        return recover_expanded_cell(fields, result, canonical, inversion);
    }();
    if (result.prescribed_surface_tension_N_per_m == 0)
        result.temperature_seed_K = recovered.temperature_K;
    if (recovered_volume_m3)
        *recovered_volume_m3 = recovered.volume_m3;
    return result;
}

double eqmom_gas_volume_fraction(double eos_volume, double bulk_volume)
{
    require(std::isfinite(bulk_volume) && bulk_volume > 0., "EQMOM stage bulk volume must be finite and positive.");
    require(std::isfinite(eos_volume) && eos_volume >= 0. && eos_volume < bulk_volume,
        "EQMOM donor EOS gas volume fraction must be in [0, 1).");
    const double fraction = eos_volume / bulk_volume;
    require(fraction < 1. && (eos_volume == 0. || fraction > 0.),
        "EQMOM donor EOS gas volume fraction is outside the representable interval.");
    return fraction;
}

int checked_eqmom_count(std::size_t size)
{
    require(size <= static_cast<std::size_t>(std::numeric_limits<int>::max()),
        "EQMOM collective count exceeds the communicator ordinal.");
    return static_cast<int>(size);
}

void sum_eqmom_budget(const Teuchos::Comm<int>& comm, std::span<const double> local, std::span<double> global)
{
    // Compare extents before any variable-width reduction, even on empty owners.
    const int local_width =
        local.size() == global.size() && local.size() <= static_cast<std::size_t>(std::numeric_limits<int>::max())
            ? static_cast<int>(local.size())
            : -1;
    // The negated width recovers the maximum in the same collective. The only negative sentinel is -1.
    const std::array widths{local_width, -local_width};
    std::array<int, 2> limits;
    Teuchos::reduceAll(comm, Teuchos::REDUCE_MIN, 2, widths.data(), limits.data());
    require(limits[0] >= 0 && limits[0] == -limits[1], "EQMOM budget reduction layouts disagree.");
    if (limits[0] > 0)
        Teuchos::reduceAll(comm, Teuchos::REDUCE_SUM, limits[0], local.data(), global.data());
}

Mesh::Vec3 eqmom_planar_face_offset(const Mesh& mesh, LO face, LO cell)
{
    if (std::holds_alternative<Mesh::CartesianPtr>(mesh.variant()))
    {
        // A half width retains transverse alignment and avoids subtracting large coordinates.
        const double orientation = mesh.owner_cell(face) == cell ? 1. : -1.;
        return mesh.face_normal(face) * (orientation * mesh.cell_to_face_distance(face, cell));
    }
    return mesh.face_center_vector(face, cell);
}

double eqmom_normal_drift(const Mesh::Vec3& area, const Vector& drift)
{
    return qbmm_explicit_detail::projected_rate(0., area, drift);
}

double eqmom_family_face_rate(const Face& carrier, LO face, const EqmomPlanarContext* planar, const Mesh::Vec3& area,
    const Vector& owner, const Vector& neighbor, double owner_distance, double neighbor_distance)
{
    const double distance = owner_distance + neighbor_distance;
    require(owner_distance > 0. && neighbor_distance > 0. && std::isfinite(distance),
        "EQMOM shared family drift needs finite positive face distances.");
    const bool absolute = planar && planar->absolute_carrier;
    const double carrier_rate = absolute ? planar->absolute_carrier->owned_value(face) : carrier.local_value(face);
    const double mesh_sweep = absolute ? planar->ale.face_mesh_fluxes()[face] : 0.;
    if (owner_distance == neighbor_distance)
        return qbmm_explicit_detail::projected_rate(carrier_rate, area, owner, &neighbor, mesh_sweep);

    const double weight = owner_distance / distance;
    const Vector drift{std::lerp(owner.x, neighbor.x, weight), std::lerp(owner.y, neighbor.y, weight),
        std::lerp(owner.z, neighbor.z, weight)};
    return qbmm_explicit_detail::projected_rate(carrier_rate, area, drift, nullptr, mesh_sweep);
}

std::vector<EqmomPlanarFaceGeometry> capture_eqmom_planar_faces(const Mesh& mesh)
{
    const auto execution = acquire_mesh_execution(mesh);
    std::vector<EqmomPlanarFaceGeometry> result(mesh.num_faces());
    for (std::size_t f = 0; f < result.size(); ++f)
    {
        const auto face = static_cast<LO>(f);
        const auto owner = mesh.owner_cell(face), neighbor = mesh.neighbor_cell(face);
        if (!required_transport_face(mesh, face, owner, neighbor))
            continue;
        result[f].area = mesh.face_area_vector(face);
        if (mesh.is_geometry_exterior_face(face))
            continue;
        if (owner < 0 || neighbor < 0)
            continue; // Overlap fringe faces do not enter any owned donor reconstruction.
        result[f].owner_to_neighbor = mesh.cell_center_vector(face, owner);
        result[f].owner_to_face = eqmom_planar_face_offset(mesh, face, owner);
        result[f].neighbor_to_face = eqmom_planar_face_offset(mesh, face, neighbor);
    }
    return result;
}

EqmomStageGeometry::EqmomStageGeometry(
    const Mesh& mesh, const EqmomPlanarContext* planar, double duration, double remaining)
    : d_mesh(mesh), d_planar(planar), d_from_old(remaining >= .5 * duration),
      d_fraction((d_from_old ? duration - remaining : remaining) / duration)
{
}

double EqmomStageGeometry::interpolate(double old_value, double new_value) const
{
    return d_from_old ? std::lerp(old_value, new_value, d_fraction) : std::lerp(new_value, old_value, d_fraction);
}

Mesh::Vec3 EqmomStageGeometry::interpolate(const Mesh::Vec3& old_value, const Mesh::Vec3& new_value) const
{
    return {interpolate(old_value.x, new_value.x), interpolate(old_value.y, new_value.y),
        interpolate(old_value.z, new_value.z)};
}

bool EqmomStageGeometry::escape(LO face) const noexcept
{
    return d_planar && d_planar->escape_faces && (*d_planar->escape_faces)[face] != 0;
}

double EqmomStageGeometry::volume(LO cell) const
{
    return d_planar ? interpolate(d_planar->ale.old_cell_volumes()[cell], d_planar->ale.new_cell_volumes()[cell])
                    : d_mesh.cell_volume(cell);
}

Mesh::Vec3 EqmomStageGeometry::area(LO face) const
{
    const auto current = d_mesh.face_area_vector(face);
    return d_planar ? interpolate(d_planar->old_faces[face].area, current) : current;
}

Mesh::Vec3 EqmomStageGeometry::displacement(LO face, LO cell) const
{
    const auto current = d_mesh.cell_center_vector(face, cell);
    if (!d_planar)
        return current;
    const auto& previous = d_planar->old_faces[face].owner_to_neighbor;
    return interpolate(d_mesh.owner_cell(face) == cell ? previous : previous * -1., current);
}

Mesh::Vec3 EqmomStageGeometry::face_offset(LO face, LO cell) const
{
    if (!d_planar)
        return d_mesh.face_center_vector(face, cell);
    const auto& previous = d_planar->old_faces[face];
    return interpolate(d_mesh.owner_cell(face) == cell ? previous.owner_to_face : previous.neighbor_to_face,
        eqmom_planar_face_offset(d_mesh, face, cell));
}

double EqmomStageGeometry::face_distance(LO face, LO cell) const
{
    if (!d_planar)
        return d_mesh.cell_to_face_distance(face, cell);
    const auto offset = face_offset(face, cell);
    return std::hypot(offset.x, offset.y, offset.z);
}

void validate_eqmom_transport(const Mesh& mesh, const Face& carrier, const EqmomTransportFieldState& fields,
    double duration_s, const EqmomPlanarContext* planar, bool allow_surface_escape, EqmomBudgetSnapshot* initial_budget)
{
    collective_detail::require_uniform_value(mesh, int(planar != nullptr), "EQMOM planar transport selection");
    int has_work_origin = 0;
    if (planar)
    {
        collective_detail::require_uniform_value(
            mesh, int(planar->escape_faces.has_value()), "EQMOM planar transport surface escape");
        collective_detail::require_uniform_value(
            mesh, static_cast<unsigned>(planar->escape_policy), "EQMOM planar transport outlet policy");
        planar->ale.validate(mesh, duration_s);
        const int local = !planar->accepted_material_volumes.empty();
        Teuchos::reduceAll(*mesh.owned_cell_map()->getComm(), Teuchos::REDUCE_MAX, 1, &local, &has_work_origin);
    }
    collective_detail::collective_local_validation(mesh, "EQMOM mesh and transport input",
        [&]
        {
            validate_binding(fields);
            (void) EqmomExpandedLayout(*fields.schema);
            (void) checked_eqmom_count(fields.schema->canonical_bytes().size());
            const bool cartesian = std::holds_alternative<Mesh::CartesianPtr>(mesh.variant());
            const bool supported =
                cartesian || (planar && (std::holds_alternative<Mesh::CylindricalPtr>(mesh.variant()) ||
                                            std::holds_alternative<Mesh::SemiStructuredPtr>(mesh.variant()) ||
                                            std::holds_alternative<Mesh::MultiRegionPtr>(mesh.variant())));
            require(&carrier.mesh() == &mesh && fields.cells.size() == mesh.num_owned_cells() && supported &&
                        std::isfinite(duration_s) && duration_s > 0,
                "EQMOM transport requires compatible fixed Cartesian or certified planar geometry and native stocks.");
            if (planar)
            {
                validate_eqmom_planar_topology(mesh, planar->allow_cylindrical_azimuthal_periodicity);
                require(planar->old_faces.size() == mesh.num_faces(), "EQMOM old planar face layout differs.");
                const bool intact = planar->escape_policy == EqmomEscapePolicy::IntactBubbles;
                require(planar->escape_policy == EqmomEscapePolicy::CapillaryFree || (intact && planar->escape_faces),
                    "Invalid EQMOM outlet policy or missing escape cap.");
                if (const auto& escape = planar->escape_faces)
                    require(allow_surface_escape && (!fields.surface_tension || intact) &&
                                escape->size() == mesh.num_faces(),
                        "EQMOM escape requires explicit transport, a matching gas-pressure policy and a local cap mask.");
                if (has_work_origin)
                    require(planar->accepted_material_volumes.size() == mesh.num_owned_cells() &&
                                std::ranges::all_of(planar->accepted_material_volumes,
                                    [](double volume) { return std::isfinite(volume) && volume >= 0.; }),
                        "EQMOM accepted planar material-volume origin differs from its native owned-cell layout.");
                for (const auto& f : planar->old_faces)
                    require(finite_vector(f.owner_to_neighbor) && finite_vector(f.owner_to_face) &&
                                finite_vector(f.neighbor_to_face) && finite_vector(f.area),
                        "Nonfinite EQMOM old planar face geometry.");
            }
            for (std::size_t c = 0; c < mesh.num_owned_cells(); ++c)
            {
                require(std::isfinite(mesh.cell_volume(static_cast<LO>(c))) && mesh.cell_volume(static_cast<LO>(c)) > 0,
                    "Invalid EQMOM bulk cell volume.");
                if (!initial_budget)
                    (void) expand_eqmom_cell(fields, fields.cells[c]);
            }
            if (initial_budget)
                initial_budget->capture(fields, planar ? planar->accepted_material_volumes : std::span<const double>{});
            for (std::size_t f = 0; f < mesh.num_faces(); ++f)
            {
                const auto face = static_cast<LO>(f);
                const auto owner = mesh.owner_cell(face), neighbor = mesh.neighbor_cell(face);
                if (planar && planar->escape_faces && (*planar->escape_faces)[f] != 0)
                    require(mesh.is_geometry_exterior_face(face) && mesh.is_boundary_face(face) &&
                                (!mesh.is_owned_face(face) ||
                                    (owner >= 0 && static_cast<std::size_t>(owner) < mesh.num_owned_cells())),
                        "EQMOM escape faces require a physical boundary with a canonical donor.");
                // The overlap can contain faces of ghost cells beyond the
                // one-ring stencil. Only owned or incident faces carry packets here.
                if (!required_transport_face(mesh, face, owner, neighbor))
                    continue;
                const bool wall = mesh.is_geometry_exterior_face(face);
                const double rate = carrier.local_value(face);
                const double area = mesh.face_area(face);
                require(std::isfinite(rate) && finite_vector(mesh.face_area_vector(face)) && std::isfinite(area) &&
                            (area > 0 || (planar && wall && area >= 0)),
                    "EQMOM transport requires finite canonical face metrics and carrier flux.");
                if (wall)
                    require(!(std::abs(rate) > 0) && (!planar || mesh.is_boundary_face(face)),
                        "EQMOM transport requires zero relative carrier flux on physical boundaries.");
                else
                {
                    require(mesh.is_interior_face(face) && owner >= 0 && neighbor >= 0 && owner != neighbor &&
                                static_cast<std::size_t>(owner) < mesh.num_local_cells() &&
                                static_cast<std::size_t>(neighbor) < mesh.num_local_cells(),
                        "EQMOM transport requires an interior face with both native cell traces.");
                }
            }
        });
    collective_detail::require_uniform_value(mesh, duration_s, "EQMOM transport duration");
    validate_schema_agreement(mesh, fields);
    validate_carrier_halo(mesh, carrier);
}

void EqmomBudgetSnapshot::capture(
    const EqmomTransportFieldState& fields, std::span<const double> accepted_material_volumes)
{
    require(
        fields.schema && (accepted_material_volumes.empty() || accepted_material_volumes.size() == fields.cells.size()),
        "Invalid EQMOM budget cell or schema layout.");
    const auto width = EqmomExpandedLayout(*fields.schema).total_channels + 1;
    require(fields.cells.size() <= d_channels.max_size() / width, "EQMOM budget snapshot exceeds its storage limit.");
    d_num_cells = d_width = 0;
    d_channels.clear();
    d_channels.reserve(fields.cells.size() * width);
    for (std::size_t c = 0; c < fields.cells.size(); ++c)
    {
        const auto& cell = fields.cells[c];
        append_expanded_cell(fields, cell, d_channels);
        d_channels.push_back(
            accepted_material_volumes.empty() ? cell.advected_material_volume_m3 : accepted_material_volumes[c]);
    }
    d_num_cells = fields.cells.size();
    d_width = width;
    d_schema_fingerprint = fields.schema->fingerprint();
}

namespace
{
template<class Prepare>
void check_eqmom_budget_impl(const Mesh& mesh, const EqmomBudgetSnapshot& first, const EqmomBudgetSnapshot& last,
    std::span<const std::vector<double>> escaped, std::span<const Sum> reduction_changes, const Prepare& prepare)
{
    std::vector<double> local_max, scale, operands, combined;
    collective_detail::collective_local_validation(mesh, "EQMOM physical budget setup",
        [&]
        {
            prepare();
            const auto width = first.width();
            require(width > 0 && width == last.width() && first.schema_fingerprint() == last.schema_fingerprint() &&
                        first.num_cells() == mesh.num_owned_cells() && first.num_cells() == last.num_cells(),
                "Invalid EQMOM budget cell or schema layout.");
            require(reduction_changes.empty() || reduction_changes.size() == width - 1,
                "Invalid EQMOM reduction budget layout.");
            (void) checked_eqmom_count(2 * width);
            local_max.assign(width, 0.);
            scale.resize(width);
            operands.resize(2 * width);
            combined.resize(operands.size());
            for (std::size_t c = 0; c < first.num_cells(); ++c)
            {
                const auto old = first.cell(c), now = last.cell(c);
                for (std::size_t k = 0; k < width; ++k)
                    local_max[k] = std::max({local_max[k], std::abs(old[k]), std::abs(now[k])});
            }
            for (const auto& packet : escaped)
            {
                require(packet.size() == width, "Invalid EQMOM escaped budget packet layout.");
                for (std::size_t k = 0; k < width; ++k)
                {
                    require(std::isfinite(packet[k]), "Nonfinite EQMOM escaped budget packet.");
                    local_max[k] = std::max(local_max[k], std::abs(packet[k]));
                }
            }
            for (std::size_t k = 0; k < reduction_changes.size(); ++k)
                for (const double part : reduction_changes[k].components())
                {
                    require(std::isfinite(part), "Nonfinite EQMOM reduction budget change.");
                    local_max[k] = std::max(local_max[k], std::abs(part));
                }
        });
    const auto& comm = *mesh.owned_cell_map()->getComm();
    const auto width = scale.size();
    Teuchos::reduceAll(comm, Teuchos::REDUCE_MAX, checked_eqmom_count(width), local_max.data(), scale.data());
    for (std::size_t k = 0; k < width; ++k)
    {
        if (!(scale[k] > 0))
            continue;
        Sum residual, gross;
        for (std::size_t c = 0; c < first.num_cells(); ++c)
        {
            const double a = first.cell(c)[k] / scale[k], b = last.cell(c)[k] / scale[k];
            residual += b;
            residual += -a;
            gross += std::abs(a);
            gross += std::abs(b);
        }
        for (const auto& packet : escaped)
        {
            const double leaving = packet[k] / scale[k];
            residual += leaving;
            gross += std::abs(leaving);
        }
        if (k < reduction_changes.size())
            for (const double part : reduction_changes[k].components())
                residual += -part / scale[k];
        operands[k] = residual.value();
        operands[k + width] = gross.value();
    }
    sum_eqmom_budget(comm, operands, combined);
    constexpr double tolerance = 4096 * epsilon;
    for (std::size_t k = 0; k < width; ++k)
        require(std::isfinite(combined[k]) && std::isfinite(combined[k + width]) &&
                    std::abs(combined[k]) <= tolerance * combined[k + width],
            "EQMOM transport failed an extensive species, segment moment, energy or work-volume budget.");
}
} // namespace

void check_eqmom_budget(const Mesh& mesh, const EqmomBudgetSnapshot& before, const EqmomBudgetSnapshot& after,
    std::span<const std::vector<double>> escaped, std::span<const Sum> reduction_changes)
{
    check_eqmom_budget_impl(mesh, before, after, escaped, reduction_changes, [] {});
}

void check_eqmom_closed_budget(const Mesh& mesh, const EqmomTransportFieldState& before,
    const EqmomTransportFieldState& after, std::span<const double> accepted_material_volumes)
{
    check_eqmom_budget(mesh, before, after, accepted_material_volumes, {});
}

void check_eqmom_budget(const Mesh& mesh, const EqmomTransportFieldState& before, const EqmomTransportFieldState& after,
    std::span<const double> accepted_material_volumes, std::span<const std::vector<double>> escaped,
    std::span<const Sum> reduction_changes)
{
    EqmomBudgetSnapshot first, last;
    check_eqmom_budget_impl(mesh, first, last, escaped, reduction_changes,
        [&]
        {
            require(before.schema && after.schema && before.schema->fingerprint() == after.schema->fingerprint() &&
                        before.cells.size() == mesh.num_owned_cells() && before.cells.size() == after.cells.size(),
                "Invalid EQMOM budget cell or schema layout.");
            first.capture(before, accepted_material_volumes);
            last.capture(after);
        });
}

double select_eqmom_substep(double remaining, double limit)
{
    require(std::isfinite(remaining) && remaining > 0 && limit > 0,
        "EQMOM transport step limit or remaining time is invalid.");
    double step = remaining;
    while (step > limit)
        step *= .5;
    require(step > 0 && (step >= remaining || remaining - step < remaining),
        "EQMOM binary64 time subdivision cannot advance the interval.");
    return step;
}
} // namespace SimpleFluid::Reacting::eqmom_transport_detail
