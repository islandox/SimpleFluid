/** @file UpwindFace.hh
 * @brief Owner-oriented, unweighted upwind contributions to a stored transport row.
 */
#pragma once

#include "FVM/details/operators/FlatMatrixRow.hh"
#include "FVM/details/operators/MeshFaceGeometry.hh"
#include "dataclass/vec3.hh"

#include <cstddef>

namespace SimpleFluid::FVM::detail
{

template<class Scalar> void add_upwind_inflow(Scalar& rhs, auto, Scalar outward_flux, Scalar value)
{
    rhs -= outward_flux * value;
}

template<class Scalar> void add_upwind_inflow(auto& rhs, auto cell, Scalar outward_flux, const vec3<Scalar>& value)
{
    for (size_t component = 0; component < 3; ++component)
        rhs.sumIntoLocalValue(cell, component, -outward_flux * value.component(component));
}

template<class Face, class Local, class Scalar>
void add_upwind_face(const auto& mesh, const Face& face, Local cell, FlatMatrixRow<Local, Scalar>& row,
    const auto& read_flux, const auto& locations, const auto& boundary_value, auto& rhs)
{
    // The cached graph must admit either flux sign on the next assembly.
    if constexpr (Face::interior)
        row.ensure(face.other);

    const auto owner_flux = read_flux(face.face_lid);
    const auto outward_flux = Face::owned_orientation ? owner_flux : -owner_flux;
    if (outward_flux >= Scalar{})
        row.add(cell, outward_flux);
    else if constexpr (Face::interior)
        row.add(face.other, outward_flux);
    else if constexpr (Face::boundary)
    {
        const auto index = packed_face_local_id(mesh, face.face_lid);
        if (index < locations.size() && locations[index].active)
        {
            const auto& location = locations[index];
            add_upwind_inflow(rhs, cell, outward_flux, boundary_value(location.batch_id, location.in_batch_id));
        }
    }
}

} // namespace SimpleFluid::FVM::detail
