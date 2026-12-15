/** @file LowMachPlanarGeometry.hh
 * @brief Topology admitted by the affine composite low-Mach operators.
 */
#pragma once

#include "geometry/mesh/MultiRegionMesh.hh"
#include "utils/export_helper.hh"
#include <algorithm>
#include <variant>

namespace SimpleFluid::Reacting::low_mach_detail
{
/** MultiRegionMesh checks complete patch coverage, opposing outward areas
 * and connectivity. A planar coarse/fine join exposes the fine faces as
 * canonical interiors on both sides. A coincident swept-RZ seam is a
 * conforming pair without a periodic displacement.
 */
[[nodiscard]] SIMPLEFLUID_SOLVERS_LOCAL inline bool closed_affine_composite(const Meshes::MultiRegionMesh& mesh)
{
    using Family = Meshes::RegionLayout::Family;
    if (!mesh.supports_axial_motion())
        return false;
    for (size_t r = 0; r < mesh.regions().size(); ++r)
    {
        const auto& layout = mesh.region_layout(r);
        if ((layout.family != Family::Rectilinear && layout.family != Family::Extruded) ||
            std::ranges::any_of(layout.periodic, [](bool value) { return value; }))
            return false;
        if (const auto* layer = std::get_if<Meshes::NativeIsoRegion<Meshes::SemiStructuredXY_Z>>(&mesh.regions()[r]))
            if (layer->topology().native().indexer().axial_periodic)
                return false;
    }
    for (const auto& join : mesh.interfaces())
    {
        if (const auto* patch = std::get_if<Meshes::StructuredPatchInterface>(&join))
        {
            if (patch->periodic_translation)
                return false;
        }
        else if (!std::holds_alternative<Meshes::ExplicitConformingInterface>(join) &&
                 !std::holds_alternative<Meshes::NonconformingInterface>(join))
            return false;
    }
    return true;
}
} // namespace SimpleFluid::Reacting::low_mach_detail
