/** @file GaussLinearGradientCache.ipp
 * @brief Apply native Gauss-linear cache layouts with live boundary providers.
 */
#pragma once

#include "FVM/details/GaussLinearRow.hh"
#include "FVM/details/StoredMeshIdentity.hh"

namespace SimpleFluid::FVM::detail
{

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType, class Field, class Output, class... Providers>
void cached_gauss_linear_gradient(const Field& field, Output& gradients,
    const GaussLinearGradientCache<Pack, MeshType>& cache, Providers&... providers)
{
    using local_ordinal_type = typename Pack::local_ordinal_type;
    using Row = GaussLinearRow<typename Field::value_type>;

    require_same_stored_mesh(field, gradients, "gauss_linear_cell_gradient");
    const auto execution = acquire_mesh_execution(field.mesh());
    cache.require_mesh(field.mesh());
    const auto local_values = field.local_read_view();
    auto gradient_values = gradients.owned_write_view();

    const auto apply = [&](const auto& volumes, auto visit_faces)
    {
        for (size_t owned = 0; owned < volumes.size(); ++owned)
        {
            const auto cell = static_cast<local_ordinal_type>(owned);
            Row row(local_values, cell);
            visit_faces(owned, row);
            row.write(gradient_values, cell, volumes[owned]);
        }
    };

    // Layered rows store topology separately from metrics. Other mixed rows
    // carry both in the same face record.
    const auto add_face = [&](Row& row, const auto& topology, const auto& metric)
    {
        const auto value =
            topology.interior
                ? row.interior(local_values, topology.other_lid, metric.cell_distance, metric.other_distance)
                : row.boundary(topology.boundary, [&] { return metric.normal_distance; }, providers...);
        row.add(metric.area, value);
    };

    if (const auto* structured = cache.structured_geometry())
    {
        apply(structured->volumes,
            [&](size_t owned, Row& row)
            {
                const auto index = structured->rows[owned];
                if ((index & 1) == 0)
                {
                    const auto& faces = structured->interior[index >> 1];
                    for (size_t i = 0; i < faces.areas.size(); ++i)
                        row.add(faces.areas[i], row.interior(local_values, faces.other_lids[i], faces.cell_distances[i],
                                                    faces.other_distances[i]));
                }
                else
                    for (const auto& face : structured->boundary[index >> 1])
                        add_face(row, face, face);
            });
    }
    else if (const auto* layered = cache.layered_geometry())
    {
        const auto& topology = *layered->topology;
        apply(layered->volumes,
            [&](size_t owned, Row& row)
            {
                const auto index = topology.rows[owned];
                const auto slot = index >> 1;
                if ((index & 1) == 0)
                {
                    for (size_t i = topology.interior_offsets[slot]; i < topology.interior_offsets[slot + 1]; ++i)
                        row.add(layered->areas[i], row.interior(local_values, topology.other_lids[i],
                                                       layered->cell_distances[i], layered->other_distances[i]));
                }
                else
                    for (size_t i = topology.boundary_offsets[slot]; i < topology.boundary_offsets[slot + 1]; ++i)
                        add_face(row, topology.boundary[i], layered->boundary[i]);
            });
    }
    else
    {
        const auto& geometry = cache.geometry();
        apply(geometry.volumes,
            [&](size_t owned, Row& row)
            {
                for (size_t i = geometry.offsets[owned]; i < geometry.offsets[owned + 1]; ++i)
                    add_face(row, geometry.faces[i], geometry.faces[i]);
            });
    }
}

} // namespace SimpleFluid::FVM::detail
