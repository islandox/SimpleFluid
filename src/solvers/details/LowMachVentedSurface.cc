/** @file LowMachVentedSurface.cc
 * @brief Ambient datum and conservative sectional escape ledgers.
 */
#include "solvers/details/LowMachVentedSurface.hh"

#include "FVM/FieldViewAccess.hh"
#include "equations/CollectiveValidation.hh"
#include "equations/details/LinearSolverOptionAgreement.hh"
#include "solvers/details/LowMachEqmomNativeThermal.hh"
#include "solvers/details/LowMachEqmomState.hh"
#include "utils/CompensatedSum.hh"
#include "utils/Require.hh"
#include "utils/details/Binary64Arithmetic.hh"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace SimpleFluid::Reacting::vented_detail
{
namespace
{
using Sum = detail::CompensatedSum<double>;
using collective_detail::collective_local_validation;
using collective_detail::require_uniform_value;

} // namespace

void HeightSeed::capture_faces(const Mesh& mesh, const Flow::Traits::vector_cell_type& velocity,
    const Flow::Traits::scalar_face_type& flux, std::span<const double> sweep)
{
    const auto velocities = velocity.local_read_view();
    const auto rates = flux.local_read_view();
    faces.resize(mesh.num_owned_faces());
    for (size_t f = 0; f < faces.size(); ++f)
    {
        const auto face = static_cast<LO>(f);
        if (mesh.is_geometry_exterior_face(face))
            continue;
        const auto owner = mesh.owner_cell(face);
        const auto neighbor = mesh.opposite_or_periodic_neighbor_cell(face, owner);
        // The pressure projection synchronized both adjacent velocities on the live trial geometry.
        const auto left = FVM::detail::vector_view_value<Flow::Pack>(velocities, owner);
        const auto right = FVM::detail::vector_view_value<Flow::Pack>(velocities, neighbor);
        faces[f] = {mesh.face_area_vector(face), (left + right) * .5, rates(face, 0), sweep[f]};
    }
}

bool HeightSeed::admissible(const Flow::Options& options, size_t c, Flow::Vector velocity, double gauge) const
{
    const auto& cell = cells[c];
    const auto absolute = pressure + gauge;
    const auto change = gauge - cell.mechanical_pressure;
    if (!std::isfinite(absolute) || !std::isfinite(velocity.x) || !std::isfinite(velocity.y) ||
        !std::isfinite(velocity.z))
        return false;
    for (size_t a = 0; a < cell.phases.size(); ++a)
    {
        const auto& phase = cell.phases[a];
        const auto bounds = eqmom_native_detail::pressure_temperature_bounds(options, phase, a);
        // Transport uses the projected pressure. Source rates use the last caloric pressure
        // shifted by the same increment. A vacant slot may receive material on this trial.
        const auto source = phase.temperature == 0. ? absolute : phase.absolute_pressure + change;
        if (phase.temperature != 0. &&
            !(phase.temperature >= bounds.minimum_temperature && phase.temperature <= bounds.maximum_temperature))
            return false;
        if (!(absolute >= bounds.minimum_pressure && absolute <= bounds.maximum_pressure &&
                source >= bounds.minimum_pressure && source <= bounds.maximum_pressure))
            return false;
    }
    return true;
}

bool HeightSeed::prepare(
    const Mesh& mesh, const Flow::Options& options, const Flow::State& accepted, std::span<const double> sweep)
{
    if (cells.size() != accepted.cells.size() || faces.size() != mesh.num_owned_faces() ||
        sweep.size() < faces.size() || (!resolution.empty() && resolution.size() != cells.size()) ||
        !(pressure >= options.minimum_pressure && pressure <= options.maximum_pressure))
        return false;
    if (!lagged_conductivity.empty() &&
        (lagged_conductivity.size() != cells.size() ||
            !std::ranges::all_of(lagged_conductivity, [](double k) { return std::isfinite(k) && k >= 0.; })))
        return false;
    for (size_t c = 0; c < cells.size(); ++c)
    {
        const auto& cell = cells[c];
        if (cell.phases.size() != accepted.cells[c].phases.size())
            return false;
        if (!resolution.empty() &&
            (resolution[c].size() != cell.phases.size() ||
                !std::ranges::all_of(resolution[c], [](double r) { return std::isfinite(r) && r >= 0.; })))
            return false;
        for (size_t a = 0; a < cell.phases.size(); ++a)
            if (cell.phases[a].thermodynamics != accepted.cells[c].phases[a].thermodynamics)
                return false;
        if (!admissible(options, c, cell.velocity, cell.mechanical_pressure))
            return false;
    }
    for (size_t f = 0; f < faces.size(); ++f)
    {
        const auto face = static_cast<LO>(f);
        if (mesh.is_geometry_exterior_face(face))
            continue;
        // Preserve relative co-motion while the cap speed changes. Sloped faces rotate under
        // axial stretch, so the transverse velocity also sees a change in oriented area.
        // The transferred iterate is absolute. Transport subtracts this trial's sweep once.
        auto& prior = faces[f];
        prior.flux = prior.projected_flux(mesh.face_area_vector(face), sweep[f]);
        if (!std::isfinite(prior.flux))
            return false;
    }
    return true;
}

void validate_boundary(const Mesh& mesh, const Flow::Options& options, const Boundary& boundary, size_t axis,
    std::optional<Flow::Vector> acceleration)
{
    const std::array controls{
        double(boundary.escape_eqmom), static_cast<double>(boundary.escape_policy), boundary.ambient_pressure};
    if (!collective_detail::uniform_controls(*mesh.owned_cell_map()->getComm(), controls))
    {
        require_uniform_value(mesh, int(boundary.escape_eqmom), "Vented sectional escape selection");
        require_uniform_value(mesh, static_cast<unsigned>(boundary.escape_policy), "Vented sectional outlet policy");
        require_uniform_value(mesh, boundary.ambient_pressure, "Vented ambient pressure");
    }
    collective_local_validation(mesh, "Native vented surface boundary",
        [&]
        {
            require(axis < 3 && boundary.cap_faces.size() == mesh.num_faces() &&
                        std::isfinite(boundary.ambient_pressure) && boundary.ambient_pressure > 0. &&
                        boundary.ambient_pressure >= options.minimum_pressure &&
                        boundary.ambient_pressure <= options.maximum_pressure,
                "Vented cap or ambient pressure is outside the supplied native model domain.");
            if (acceleration)
                require(acceleration->component((axis + 1) % 3) == 0. && acceleration->component((axis + 2) % 3) == 0.,
                    "Vented planar hydrostatic anchoring requires axial acceleration.");
            if (const auto* composite = std::get_if<Mesh::MultiRegionPtr>(&mesh.variant()))
            {
                const auto lease = acquire_mesh_execution(mesh);
                const auto& edges = (*composite)->axial_edges();
                require(axis == 2 && edges.size() == 2, "A composite vent requires the affine axial interval.");
                const double height = edges.back() - edges.front();
                for (size_t f = 0; f < mesh.num_owned_faces(); ++f)
                {
                    const auto face = static_cast<LO>(f);
                    if (!mesh.is_geometry_exterior_face(face))
                        continue;
                    const auto area = mesh.face_area_vector(face);
                    require(
                        boundary.cap(face) == (area.z > 0.), "Composite vent requires the complete outward upper cap.");
                    if (area.z == 0.)
                        continue;
                    const double plane = area.z > 0. ? edges.back() : edges.front();
                    const double scale = std::max(height, std::abs(plane));
                    require(area.x == 0. && area.y == 0. &&
                                std::abs(mesh.face_centroid(face).z - plane) <=
                                    64 * std::numeric_limits<double>::epsilon() * scale,
                        "Composite vent requires planar end caps and stationary vertical side walls.");
                }
            }
            for (size_t f = 0; f < boundary.cap_faces.size(); ++f)
                if (boundary.cap(static_cast<LO>(f)))
                    require(mesh.is_geometry_exterior_face(static_cast<LO>(f)) &&
                                mesh.face_area_vector(static_cast<LO>(f)).component(axis) > 0.,
                        "Vented cap contains a non-upper boundary face.");
            const bool intact = boundary.escape_policy == EqmomEscapePolicy::IntactBubbles;
            require(boundary.escape_policy == EqmomEscapePolicy::CapillaryFree || (intact && boundary.escape_eqmom),
                "Select a valid sectional outlet and enable escape for intact bubbles.");
            if (!boundary.escape_eqmom)
                return;
            const auto& model = options.eqmom_model;
            const bool kinetic = model.scheme == EqmomTransportScheme::KineticEuler;
            const bool linear = model.scheme == EqmomTransportScheme::RealizableLinearSSPRK2 ||
                                model.scheme == EqmomTransportScheme::TvdMc;
            require(!options.eqmom_families.empty() && (kinetic || (linear && model.use_supplied_drift)),
                "Vented escape requires sectional KineticEuler or SSPRK2/TvdMc supplied drift.");
            for (size_t a = 0; a < options.eqmom_families.size(); ++a)
                if (options.eqmom_families[a])
                {
                    const auto* law = options.eqmom_surface_tension_laws.empty()
                                          ? nullptr
                                          : options.eqmom_surface_tension_laws[a].get();
                    require(!law || law->identically_zero || intact,
                        "Active surface tension requires intact bubble escape.");
                    require(!kinetic || model.use_supplied_drift ||
                                (!options.eqmom_slip_laws.empty() && options.eqmom_slip_laws[a]),
                        "Vented kinetic escape requires a supplied drift or sample law.");
                }
        });
}

double top_pressure_offset(const Mesh& mesh, const Boundary& boundary, const ScalarField& density,
    const ScalarField& mechanical, Flow::Vector acceleration)
{
    std::array<double, 2> local{}, global{};
    collective_local_validation(mesh, "Ambient cap hydrostatic pressure datum",
        [&]
        {
            Sum area, pressure;
            for (size_t f = 0; f < mesh.num_owned_faces(); ++f)
            {
                const auto face = static_cast<LO>(f);
                if (!boundary.cap(face))
                    continue;
                const LO cell = mesh.owner_cell(face);
                const double face_area = mesh.face_area(face);
                const double head = acceleration.dot(mesh.face_centroid(face) - mesh.cell_centroid(cell));
                const double top = std::fma(density.owned_value(cell), head, mechanical.owned_value(cell));
                require(std::isfinite(top) && face_area > 0., "Unrepresentable ambient cap datum.");
                area += face_area;
                detail::binary64::append_product(pressure, top, face_area);
            }
            local = {area.value(), pressure.value()};
        });
    Teuchos::reduceAll(*mesh.owned_cell_map()->getComm(), Teuchos::REDUCE_SUM, 2, local.data(), global.data());
    require(
        std::isfinite(global[0]) && global[0] > 0. && std::isfinite(global[1]), "Vented cap datum has no finite area.");
    return global[1] / global[0];
}

void anchor_pressure(const Mesh& mesh, const Boundary& boundary, const ScalarField& density, ScalarField& mechanical,
    Flow::Vector acceleration)
{
    const double offset = top_pressure_offset(mesh, boundary, density, mechanical, acceleration);
    if (offset == 0.)
        return;
    collective_local_validation(mesh, "Ambient cap mechanical gauge",
        [&]
        {
            for (size_t c = 0; c < mesh.num_owned_cells(); ++c)
            {
                const auto cell = static_cast<LO>(c);
                const double value = mechanical.owned_value(cell) - offset;
                require(std::isfinite(value), "Vented cap mechanical gauge overflows.");
                mechanical.set_owned_value(cell, value);
            }
        });
    mechanical.sync_ghosts();
}

void add_escape_impulse(const Flow::PhaseFaceTransport& face, std::array<Sum, 3>& impulse)
{
    for (const auto& packet : face.eqmom_flux)
        if (packet)
            for (size_t axis = 0; axis < impulse.size(); ++axis)
                impulse[axis] += -packet->forward.momentum[axis];
}

EscapeTotals accumulate_escape(const Mesh& mesh, const Flow::Options& options, const Boundary& boundary,
    std::span<const Flow::PhaseFaceTransport> faces, std::vector<std::optional<Flow::EqmomEscapeReceipt>>& published)
{
    EscapeTotals totals;
    if (!boundary.escape_eqmom)
        return totals;
    std::vector<Sum> species;
    collective_local_validation(mesh, "Vented sectional escape ledger layout",
        [&]
        {
            published.resize(options.eqmom_families.size());
            totals.moles.resize(
                (*std::ranges::find_if(options.eqmom_families, [](const auto& value) { return bool(value); }))
                    ->catalog()
                    .species()
                    .size());
            species.resize(totals.moles.size());
        });
    Sum mass, energy;
    std::array<Sum, 3> momentum;
    for (size_t a = 0; a < options.eqmom_families.size(); ++a)
    {
        const auto& family = options.eqmom_families[a];
        if (!family)
            continue;
        const size_t ns = totals.moles.size(), nm = family->total_moment_width(), offset = ns + nm;
        std::vector<double> local, global;
        collective_local_validation(mesh, "Native sectional escape face receipts",
            [&]
            {
                std::vector<Sum> sums(offset + 9);
                for (size_t f = 0; f < faces.size(); ++f)
                {
                    if (!boundary.cap(static_cast<LO>(f)))
                        continue;
                    const auto& face = faces[f].eqmom_flux[a].value();
                    const auto& packet = face.forward;
                    require(face.backward.mass_kg == 0. && face.backward.material_volume_m3 == 0. &&
                                packet.material_volume_m3 >= 0. && packet.mass_kg >= 0.,
                        "Vented sectional boundary requires a strictly outward physical packet.");
                    for (size_t s = 0; s < ns; ++s)
                        sums[s] += packet.species_moles.at(s);
                    for (size_t k = 0; k < nm; ++k)
                        sums[ns + k] += packet.moments.moments.at(k);
                    sums[offset] += packet.mass_kg;
                    sums[offset + 1] += packet.internal_energy_J;
                    sums[offset + 2] += packet.material_volume_m3;
                    for (size_t axis = 0; axis < 3; ++axis)
                    {
                        sums[offset + 3 + axis] += packet.momentum[axis];
                        sums[offset + 6 + axis] += packet.drift_momentum[axis];
                    }
                }
                local.reserve(sums.size());
                for (const auto& sum : sums)
                    local.push_back(sum.value());
                global.resize(local.size());
            });
        eqmom_transport_detail::sum_eqmom_budget(*mesh.owned_cell_map()->getComm(), local, global);
        collective_local_validation(mesh, "Reduced sectional escape receipt",
            [&]
            {
                require(std::ranges::all_of(global, [](double value) { return std::isfinite(value); }),
                    "Global sectional escape channel overflows.");
                auto& receipt = published[a].emplace();
                receipt.species_moles.assign(global.begin(), global.begin() + ns);
                receipt.moments.moments.assign(global.begin() + ns, global.begin() + offset);
                Sum count;
                for (size_t r = 0; r < family->segments().size(); ++r)
                    count += receipt.moments.moments[family->moment_offset(r)];
                receipt.count = count.value();
                receipt.mass_kg = global[offset];
                receipt.internal_energy_J = global[offset + 1];
                receipt.material_volume_m3 = global[offset + 2];
                receipt.boundary_pressure_work_J = boundary.ambient_pressure * receipt.material_volume_m3;
                receipt.exported_enthalpy_J = receipt.internal_energy_J + receipt.boundary_pressure_work_J;
                require(std::isfinite(receipt.exported_enthalpy_J), "Vented sectional outlet enthalpy overflows.");
                for (size_t s = 0; s < ns; ++s)
                    species[s] += global[s];
                mass += receipt.mass_kg;
                energy += receipt.internal_energy_J;
                for (size_t axis = 0; axis < 3; ++axis)
                {
                    receipt.physical_momentum.component(axis) = global[offset + 3 + axis];
                    receipt.drift_momentum.component(axis) = global[offset + 6 + axis];
                    momentum[axis] += receipt.physical_momentum.component(axis);
                }
            });
    }
    for (size_t s = 0; s < species.size(); ++s)
        totals.moles[s] = species[s].value();
    totals.mass = mass.value();
    totals.energy = energy.value();
    for (size_t j = 0; j < 3; ++j)
        totals.momentum.component(j) = momentum[j].value();
    return totals;
}
} // namespace SimpleFluid::Reacting::vented_detail
