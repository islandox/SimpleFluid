/** @file LowMachQbmmLinearStencils.cc
 *  @brief Stage geometry, family face rates, one-ring stencils, and donor CFL.
 */
#include "solvers/details/LowMachQbmmLinearTransportDetail.hh"

#include "FVM/ALEControlVolumeState.hh"
#include "geometry/GeometryExecutionGuard.hh"

#include <algorithm>
#include <cmath>
#include <limits>

namespace SimpleFluid::Reacting::qbmm_linear_detail::implementation
{
using namespace qbmm_explicit_detail;

namespace
{
Vec3 planar_face_offset(const Mesh& mesh, LO face, LO cell)
{
    if (std::holds_alternative<Mesh::CartesianPtr>(mesh.variant()))
    {
        // Cartesian faces share the cell's transverse center. A half width
        // preserves the offset even at a large coordinate origin.
        const double sign = mesh.owner_cell(face) == cell ? 1. : -1.;
        return mesh.face_normal(face) * (sign * mesh.cell_to_face_distance(face, cell));
    }
    return mesh.face_center_vector(face, cell);
}

} // namespace

double StageGeometry::interpolate(double old_value, double new_value) const
{
    return from_old ? std::lerp(old_value, new_value, fraction) : std::lerp(new_value, old_value, fraction);
}

Vec3 StageGeometry::interpolate(const Vec3& old_offset, const Vec3& new_offset) const
{
    return {interpolate(old_offset.x, new_offset.x), interpolate(old_offset.y, new_offset.y),
        interpolate(old_offset.z, new_offset.z)};
}

StageGeometry::StageGeometry(const Mesh& mesh_, const PlanarTransportGeometry* planar_, double dt, double remaining)
    : mesh(mesh_), planar(planar_), from_old(remaining >= dt * .5),
      fraction((from_old ? dt - remaining : remaining) / dt)
{
}

double StageGeometry::volume(LO cell) const
{
    return planar ? interpolate(planar->ale.old_cell_volumes()[cell], planar->ale.new_cell_volumes()[cell])
                  : mesh.cell_volume(cell);
}

Vec3 StageGeometry::face_area_vector(LO face) const
{
    const auto current = mesh.face_area_vector(face);
    return planar ? interpolate(planar->old_faces[face].area_vector, current) : current;
}

Vec3 StageGeometry::cell_displacement(LO face, LO cell, LO neighbor, const Vec3& center, bool tvd_mc) const
{
    if (planar)
    {
        const auto old = planar->old_faces[face].owner_to_neighbor;
        return interpolate(mesh.owner_cell(face) == cell ? old : old * -1., mesh.cell_center_vector(face, cell));
    }
    return tvd_mc ? mesh.cell_center_vector(face, cell) : mesh.cell_centroid(neighbor) - center;
}

Vec3 StageGeometry::face_offset(LO face, LO cell, const Vec3& center, bool tvd_mc) const
{
    if (planar)
    {
        const auto& old = planar->old_faces[face];
        return interpolate(mesh.owner_cell(face) == cell ? old.owner_to_face : old.neighbor_to_face,
            planar_face_offset(mesh, face, cell));
    }
    return tvd_mc ? mesh.face_center_vector(face, cell) : mesh.face_centroid(face) - center;
}

namespace
{
void cell_stencils(const Mesh& mesh, const FaceRates& flux, const StageGeometry& geometry, TraceLimiter limiter,
    bool tvd_mc, std::vector<CellStencil>& stencils, std::vector<Vec3>& displacements, FaceOffsetFit& fit)
{
    stencils.resize(mesh.num_owned_cells());
    for (size_t f = 0; f < mesh.num_owned_faces(); ++f)
    {
        const auto face = static_cast<LO>(f);
        const double phi = flux.carrier(face);
        require(std::isfinite(phi) && (!mesh.is_geometry_exterior_face(face) || phi == 0),
            "QBMM linear carrier flux differs from a closed mesh.");
    }
    for (size_t c = 0; c < stencils.size(); ++c)
    {
        const auto cell = static_cast<LO>(c);
        auto& stencil = stencils[c];
        const auto center = mesh.cell_centroid(cell);
        stencil.volume = geometry.volume(cell);
        require(std::isfinite(stencil.volume) && stencil.volume > 0, "Invalid QBMM linear bulk volume.");

        stencil.outgoing_rates.assign(flux.rate_count(), Accumulator{});
        stencil.neighbors.clear();
        displacements.clear();
        for (const auto face : mesh.faces(cell))
        {
            if (mesh.is_geometry_exterior_face(face))
                continue;
            const auto neighbor = mesh.opposite_or_periodic_neighbor_cell(face, cell);
            require(neighbor >= 0 && static_cast<size_t>(neighbor) < mesh.num_local_cells() && neighbor != cell,
                "QBMM linear reconstruction requires the adjacent cell in its one-ring halo.");
            const double neighbor_volume = geometry.volume(neighbor);
            require(std::isfinite(neighbor_volume) && neighbor_volume > 0, "Invalid QBMM linear neighbor volume.");
            const auto displacement = geometry.cell_displacement(face, cell, neighbor, center, tvd_mc);
            displacements.push_back(displacement);
            stencil.neighbors.push_back({neighbor, neighbor_volume, displacement});
        }
        fit.assign(displacements);
        size_t next_neighbor = 0, next_trace = 0;
        for (const auto face : mesh.faces(cell))
        {
            if (mesh.is_geometry_exterior_face(face))
                continue;
            const size_t neighbor = next_neighbor++;
            const size_t side = mesh.owner_cell(face) == cell ? 0 : 1;
            bool has_outflow = false, has_tie = false;
            for (size_t a = 0; a < flux.rate_count(); ++a)
            {
                const double phi = flux.rate(face, a);
                const double outward = side == 0 ? phi : -phi;
                require(std::isfinite(outward), "Nonfinite QBMM linear overlap family rate.");
                if (outward > 0.)
                {
                    stencil.outgoing_rates[a] += outward;
                    has_outflow = true;
                }
                has_tie |= (outward == 0.);
            }
            if (!has_outflow && !has_tie && limiter == TraceLimiter::Outgoing)
                continue;
            if (next_trace == stencil.traces.size())
                stencil.traces.emplace_back();
            auto& wanted = stencil.traces[next_trace++];
            wanted.face = face;
            wanted.side = side;
            wanted.neighbor = neighbor;
            wanted.offset = geometry.face_offset(face, cell, center, tvd_mc);
            const bool resolved = fit.weights(wanted.offset, wanted.weights);
            require(
                resolved || !has_outflow, "QBMM linear one-ring geometry cannot reproduce this outgoing face offset.");
            if (!resolved)
            {
                // A non-transporting side may use its cell-center trace.
                wanted.weights.clear();
                wanted.center_weights.clear();
            }
            else if (tvd_mc && !fit.weights(displacements[neighbor], wanted.center_weights))
            {
                // The center difference itself is a one-sided projection
                // when the fit loses this direction to numerical rank.
                wanted.center_weights.assign(displacements.size(), 0.);
                wanted.center_weights[neighbor] = 1.;
            }
        }
        stencil.traces.resize(next_trace);
    }
}

double product_quotient(double a, double b, double divisor)
{
    const double product = a * b;
    if (std::isnormal(product) || a == 0. || b == 0.)
        return product / divisor;
    int a_shift, b_shift, divisor_shift;
    const auto leading = std::frexp(a, &a_shift) * std::frexp(b, &b_shift);
    const auto denominator = std::frexp(divisor, &divisor_shift);
    return std::scalbn(leading / denominator, a_shift + b_shift - divisor_shift);
}

double local_substep_limit(const std::vector<CellStencil>& stencils, double cap, const PlanarTransportGeometry* planar)
{
    double limit = std::numeric_limits<double>::infinity();
    for (size_t c = 0; c < stencils.size(); ++c)
    {
        const auto& stencil = stencils[c];
        double rate = 0.;
        for (const auto& outgoing : stencil.outgoing_rates)
            rate = std::max(rate, outgoing.value());
        if (rate == 0.)
            continue;
        double denominator = rate;
        if (planar && planar->ale.old_cell_volumes()[c] > planar->ale.new_cell_volumes()[c])
        {
            // On contraction the minimum volume is at the end of this substep.
            // Rearrange h*rate <= cap*(V_start - h*(V_old - V_new)/dt).
            const auto contraction = planar->ale.old_cell_volumes()[c] - planar->ale.new_cell_volumes()[c];
            denominator += product_quotient(cap, contraction, planar->ale.time_step());
        }
        limit = std::min(limit, product_quotient(cap, stencil.volume, denominator));
    }
    return limit;
}

double donor_cfl(const Accumulator& outgoing_rate, double volume, double h, double cap)
{
    const auto rate = outgoing_rate.value();
    double fraction = product_quotient(rate, h, volume);
    if (fraction >= std::nextafter(cap, 0.) && fraction <= cap && rate > 0.)
    {
        // The rounded aggregate can hide positive outflow on another face.
        auto remainder = outgoing_rate;
        remainder += -rate;
        const double swept = rate * h, allowed = cap * volume;
        double difference;
        double correction;
        if (product_has_range(swept, rate, h) && product_has_range(allowed, cap, volume))
        {
            difference = product_difference(rate, h, cap, volume, swept, allowed);
            correction = h * remainder.value();
        }
        else
        {
            const int rate_shift = std::ilogb(std::max(rate, cap));
            const int volume_shift = std::ilogb(std::max(h, volume));
            const double a = std::scalbn(rate, -rate_shift), c = std::scalbn(cap, -rate_shift);
            const double b = std::scalbn(h, -volume_shift), d = std::scalbn(volume, -volume_shift);
            difference = product_difference(a, b, c, d, a * b, c * d);
            correction = b * std::scalbn(remainder.value(), -rate_shift);
        }
        Accumulator excess;
        excess += difference;
        excess += correction;
        if (excess.value() > 0.)
            fraction = std::nextafter(cap, std::numeric_limits<double>::infinity());
    }
    return fraction;
}

double local_cfl(const std::vector<CellStencil>& stencils, double h, double cap, const StageGeometry* end_geometry)
{
    double maximum = 0;
    for (size_t c = 0; c < stencils.size(); ++c)
    {
        const auto& stencil = stencils[c];
        const double volume =
            end_geometry ? std::min(stencil.volume, end_geometry->volume(static_cast<LO>(c))) : stencil.volume;
        require(std::isfinite(volume) && volume > 0, "Invalid QBMM linear interval volume.");
        for (const auto& outgoing_rate : stencil.outgoing_rates)
            maximum = std::max(maximum, donor_cfl(outgoing_rate, volume, h, cap));
    }
    return maximum;
}

void set_supplied_rates(const TransportInputs& inputs, const TransportLayout& layout, const StageGeometry& geometry,
    const Overlap& drifts, Overlap& rates, FaceRates& flux)
{
    const auto& mesh = inputs.mesh;
    const auto& phases = layout.phases;
    const auto* planar = inputs.planar;
    flux.supplied.reset();
    validate(mesh, "QBMM linear canonical supplied-slip rates",
        [&]
        {
            const auto execution = acquire_mesh_execution(mesh);
            const auto values = rates.write();
            const auto drift = drifts.read();
            for (size_t f = 0; f < inputs.nf; ++f)
            {
                const auto face = static_cast<LO>(f);
                if (mesh.is_geometry_exterior_face(face))
                {
                    for (size_t a = 0; a < phases.size(); ++a)
                    {
                        values(face, 2 * a) = 0.;
                        values(face, 2 * a + 1) = 0.;
                    }
                    continue;
                }
                const auto owner = mesh.owner_cell(face);
                const auto neighbor = mesh.opposite_or_periodic_neighbor_cell(face, owner);
                require(owner >= 0 && neighbor >= 0 && static_cast<size_t>(owner) < mesh.num_local_cells() &&
                            static_cast<size_t>(neighbor) < mesh.num_local_cells(),
                    "QBMM linear prescribed slip requires both adjacent cells.");
                const auto area = geometry.face_area_vector(face);
                const double carrier = flux.absolute.local_value(face);
                const double mesh_sweep = planar ? planar->ale.face_mesh_fluxes()[f] : 0.;
                for (size_t a = 0; a < phases.size(); ++a)
                {
                    Vector owner_drift, neighbor_drift;
                    for (size_t axis = 0; axis < dimensions; ++axis)
                    {
                        const auto column = a * dimensions + axis;
                        owner_drift.component(axis) = drift(owner, column);
                        neighbor_drift.component(axis) = drift(neighbor, column);
                    }
                    values(face, 2 * a) = projected_rate(carrier, area, owner_drift, &neighbor_drift, mesh_sweep);
                    values(face, 2 * a + 1) = projected_rate(0., area, owner_drift, &neighbor_drift);
                }
            }
        });
    rates.synchronize();
    flux.supplied = rates.read();
}
} // namespace

void prepare_face_rates(const TransportInputs& inputs, const TransportLayout& layout,
    const Teuchos::RCP<const Map>& owned_faces, const Teuchos::RCP<const Map>& overlap_faces, ExchangeBuffers& buffers,
    FaceRates& transport_flux)
{
    const auto& mesh = inputs.mesh;
    const auto* planar = inputs.planar;
    const auto& phases = layout.phases;
    const auto& accepted = inputs.accepted;
    auto& relative_carrier = buffers.relative_carrier;
    auto& drifts = buffers.drifts;
    if (planar)
    {
        validate(mesh, "QBMM linear planar carrier and geometry",
            [&]
            {
                require(
                    planar->old_faces.size() == mesh.num_faces(), "QBMM linear planar face geometry layout differs.");
                const auto finite = [](const Vec3& value)
                { return std::isfinite(value.x) && std::isfinite(value.y) && std::isfinite(value.z); };
                require(std::ranges::all_of(planar->old_faces,
                            [&](const PlanarFaceGeometry& face)
                            {
                                return finite(face.owner_to_neighbor) && finite(face.owner_to_face) &&
                                       finite(face.neighbor_to_face) && finite(face.area_vector);
                            }),
                    "QBMM linear planar face geometry is nonfinite.");
                relative_carrier.emplace(buffers.face_import, owned_faces, overlap_faces, 1);
                const auto values = relative_carrier->write();
                for (size_t f = 0; f < inputs.nf; ++f)
                {
                    const auto face = static_cast<LO>(f);
                    const double relative =
                        transport_flux.absolute.local_value(face) - planar->ale.face_mesh_fluxes()[f];
                    require(std::isfinite(relative), "QBMM linear relative carrier flux is nonfinite.");
                    require(!mesh.is_geometry_exterior_face(face) || (mesh.is_boundary_face(face) && relative == 0.),
                        "QBMM linear planar transport requires impermeable physical walls.");
                    values(face, 0) = relative == 0. ? 0. : relative;
                }
            });
        relative_carrier->synchronize();
        transport_flux.relative = relative_carrier->read();
    }
    if (inputs.supplied_slip)
    {
        validate(mesh, "QBMM linear prescribed phase drift",
            [&]
            {
                const auto values = drifts->write();
                for (size_t c = 0; c < inputs.nc; ++c)
                {
                    require(accepted.cells[c].drift_velocity.size() == inputs.np,
                        "QBMM linear prescribed drift layout differs.");
                    for (size_t a = 0; a < phases.size(); ++a)
                        for (size_t axis = 0; axis < dimensions; ++axis)
                            values(c, a * dimensions + axis) =
                                finite_rate(accepted.cells[c].drift_velocity[phases[a]].component(axis),
                                    "QBMM linear prescribed drift is nonfinite.");
                }
            });
        drifts->synchronize();
    }
}

void rebuild_stencils(const TransportInputs& inputs, const StageGeometry& geometry, const FaceRates& flux,
    StencilWorkspace& workspace, std::vector<CellStencil>& cells)
{
    const auto& mesh = inputs.mesh;
    validate(mesh, inputs.planar ? "QBMM linear planar stage geometry" : "QBMM linear transport setup",
        [&]
        {
            const auto execution = acquire_mesh_execution(mesh);
            cell_stencils(
                mesh, flux, geometry, inputs.limiter, inputs.tvd_mc, cells, workspace.displacements, workspace.fit);
        });
}

void initialize_stencils(const TransportInputs& inputs, const TransportLayout& layout, ExchangeBuffers& buffers,
    StencilWorkspace& stencils, TraceScratch& scratch)
{
    const auto& mesh = inputs.mesh;
    const StageGeometry first_geometry(mesh, inputs.planar, inputs.dt, inputs.dt);
    if (inputs.supplied_slip)
        set_supplied_rates(inputs, layout, first_geometry, *buffers.drifts,
            *buffers.supplied_rates[stencils.active_rates], stencils.flux);
    rebuild_stencils(inputs, first_geometry, stencils.flux, stencils, stencils.cells);
    validate(mesh, "QBMM linear trace workspace",
        [&] { scratch.resize(layout.columns.block, stencils.cells, inputs.tvd_mc); });
}

double maximum(const Flow::Pack::comm_type& comm, double value)
{
    double global = 0;
    Teuchos::reduceAll(comm, Teuchos::REDUCE_MAX, 1, &value, &global);
    return global;
}

double substep_limit(const TransportInputs& inputs, const StencilWorkspace& stencils)
{
    double local_limit = 0, limit = 0;
    validate(inputs.mesh, "QBMM linear all-face CFL limit",
        [&] { local_limit = local_substep_limit(stencils.cells, inputs.cap, inputs.planar); });
    Teuchos::reduceAll(inputs.comm, Teuchos::REDUCE_MIN, 1, &local_limit, &limit);
    return limit;
}

double limit_substep(const TransportInputs& inputs, const TransportLayout& layout, ExchangeBuffers& buffers,
    StencilWorkspace& stencils, FaceRates& end_flux, double remaining, double h, TransportResult& result)
{
    const auto& mesh = inputs.mesh;
    const auto* planar = inputs.planar;
    const auto cap = inputs.cap;
    const bool moving_slip = inputs.moving_slip();
    for (;;)
    {
        h = exact_interval_substep(remaining, h);
        require(h > 0 && (h == remaining || remaining - h < remaining),
            "QBMM linear subcycle has no representable time progress.");
        const StageGeometry end_geometry(mesh, planar, inputs.dt, remaining - h);
        if (moving_slip)
        {
            set_supplied_rates(inputs, layout, end_geometry, *buffers.drifts,
                *buffers.supplied_rates[1 - stencils.active_rates], end_flux);
            rebuild_stencils(inputs, end_geometry, end_flux, stencils, stencils.end_cells);
        }
        double local_used = 0;
        validate(mesh, "QBMM linear fractions actually used",
            [&]
            {
                local_used = local_cfl(stencils.cells, h, cap, planar && !moving_slip ? &end_geometry : nullptr);
                if (moving_slip)
                    local_used = std::max(local_used, local_cfl(stencils.end_cells, h, cap, nullptr));
            });
        const double used = maximum(inputs.comm, local_used);
        if (used <= cap)
        {
            result.maximum_cfl = std::max(result.maximum_cfl, used);
            break;
        }
        const double smaller = std::nextafter(h, 0.);
        if (moving_slip)
        {
            const double rescaled = h * (cap / used);
            h = std::min(smaller, rescaled > 0. ? rescaled : h * .5);
        }
        else
            h = smaller;
    }
    return h;
}
} // namespace SimpleFluid::Reacting::qbmm_linear_detail::implementation

namespace SimpleFluid::Reacting::qbmm_linear_detail
{
using namespace implementation;

std::vector<PlanarFaceGeometry> capture_planar_face_geometry(const Mesh& mesh)
{
    const auto execution = acquire_mesh_execution(mesh);
    std::vector<PlanarFaceGeometry> faces(mesh.num_faces());
    for (size_t f = 0; f < faces.size(); ++f)
    {
        const auto face = static_cast<LO>(f);
        if (mesh.is_geometry_exterior_face(face))
            continue;
        const auto owner = mesh.owner_cell(face), neighbor = mesh.neighbor_cell(face);
        if (owner < 0 || neighbor < 0)
            continue; // Fringe faces have no owned row in the reconstruction.
        faces[f] = {mesh.cell_center_vector(face, owner), planar_face_offset(mesh, face, owner),
            planar_face_offset(mesh, face, neighbor), mesh.face_area_vector(face)};
    }
    return faces;
}
} // namespace SimpleFluid::Reacting::qbmm_linear_detail
