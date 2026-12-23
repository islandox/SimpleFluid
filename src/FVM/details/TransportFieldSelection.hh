/** @file TransportFieldSelection.hh
 * @brief Categories for collective validation of optional transport fields.
 */
#pragma once

namespace SimpleFluid::FVM::detail
{

enum class TransportFieldSelection : int
{
    Absent = 0,
    Present = 1,
    Invalid = 2
};

template<class Mesh, class Field>
TransportFieldSelection transport_field_selection(const Mesh& mesh, const Field* field)
{
    if (field == nullptr)
        return TransportFieldSelection::Absent;
    return field->mesh_ptr().get() == &mesh ? TransportFieldSelection::Present : TransportFieldSelection::Invalid;
}

} // namespace SimpleFluid::FVM::detail
