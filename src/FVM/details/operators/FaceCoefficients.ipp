/** @file FaceCoefficients.ipp
 * @brief Inline definitions for FaceCoefficients.hh.
 */

namespace SimpleFluid::FVM::detail
{
template<class MeshType>
inline auto harmonic_face_value(const MeshType& mesh, typename MeshType::local_ordinal_type face_lid,
    typename MeshType::local_ordinal_type cell_lid, typename MeshType::local_ordinal_type other_lid,
    typename MeshType::scalar_type cell_value, typename MeshType::scalar_type other_value) ->
    typename MeshType::scalar_type
{
    using scalar_type = typename MeshType::scalar_type;

    if (cell_value < scalar_type{} || other_value < scalar_type{})
    {
        throw std::invalid_argument("harmonic_face_value requires non-negative cell values.");
    }
    if (cell_value == scalar_type{} || other_value == scalar_type{})
    {
        return scalar_type{};
    }

    const auto face_id = query_face_id(mesh, face_lid);
    const auto cell_distance = mesh.cell_to_face_distance(face_id, query_cell_id(mesh, cell_lid));
    const auto other_distance = mesh.cell_to_face_distance(face_id, query_cell_id(mesh, other_lid));
    const auto total_distance = cell_distance + other_distance;
    if (cell_distance > scalar_type{} && other_distance > scalar_type{} && total_distance > scalar_type{})
    {
        return total_distance / (cell_distance / cell_value + other_distance / other_value);
    }

    return scalar_type{2} * cell_value * other_value / (cell_value + other_value);
}

template<class MeshType, class FieldType>
inline auto harmonic_face_value(const MeshType& mesh, typename MeshType::local_ordinal_type face_lid,
    typename MeshType::local_ordinal_type cell_lid, typename MeshType::local_ordinal_type other_lid,
    const FieldType& field) -> typename MeshType::scalar_type
{
    return harmonic_face_value(
        mesh, face_lid, cell_lid, other_lid, field.local_value(cell_lid), field.local_value(other_lid));
}

template<class MeshType>
inline auto linear_face_value(const MeshType& mesh, typename MeshType::local_ordinal_type face_lid,
    typename MeshType::local_ordinal_type cell_lid, typename MeshType::local_ordinal_type other_lid,
    typename MeshType::scalar_type cell_value, typename MeshType::scalar_type other_value) ->
    typename MeshType::scalar_type
{
    using scalar_type = typename MeshType::scalar_type;
    if (cell_value < scalar_type{} || other_value < scalar_type{})
    {
        throw std::invalid_argument("linear_face_value requires non-negative cell values.");
    }

    const auto face_id = query_face_id(mesh, face_lid);
    const auto cell_distance =
        static_cast<scalar_type>(mesh.cell_to_face_distance(face_id, query_cell_id(mesh, cell_lid)));
    const auto other_distance =
        static_cast<scalar_type>(mesh.cell_to_face_distance(face_id, query_cell_id(mesh, other_lid)));
    const auto total_distance = cell_distance + other_distance;
    if (cell_distance >= scalar_type{} && other_distance >= scalar_type{} && total_distance > scalar_type{})
    {
        return (other_distance * cell_value + cell_distance * other_value) / total_distance;
    }
    return scalar_type{0.5} * (cell_value + other_value);
}

template<class MeshType>
inline auto face_coefficient_value(const MeshType& mesh, typename MeshType::local_ordinal_type face_lid,
    typename MeshType::local_ordinal_type cell_lid, typename MeshType::local_ordinal_type other_lid,
    typename MeshType::scalar_type cell_value, typename MeshType::scalar_type other_value,
    FaceCoefficientInterpolation interpolation) -> typename MeshType::scalar_type
{
    switch (interpolation)
    {
        case FaceCoefficientInterpolation::Harmonic:
            return harmonic_face_value(mesh, face_lid, cell_lid, other_lid, cell_value, other_value);
        case FaceCoefficientInterpolation::Linear:
            return linear_face_value(mesh, face_lid, cell_lid, other_lid, cell_value, other_value);
    }
    throw std::invalid_argument("Unknown face-coefficient interpolation.");
}

template<class MeshType>
inline auto interior_diffusion_coefficient(const MeshType& mesh, typename MeshType::local_ordinal_type face_lid,
    typename MeshType::local_ordinal_type cell_lid, typename MeshType::local_ordinal_type other_lid,
    typename MeshType::scalar_type diffusivity) -> typename MeshType::scalar_type
{
    using scalar_type = typename MeshType::scalar_type;

    const auto face_id = query_face_id(mesh, face_lid);
    const auto cell_id = query_cell_id(mesh, cell_lid);
    const auto d = mesh.cell_center_vector(face_id, cell_id);
    const auto d2 = d.dot(d);
    if (d2 <= scalar_type{0})
    {
        throw std::runtime_error("Cannot assemble diffusion across coincident cells " + std::to_string(cell_lid) +
                                 " and " + std::to_string(other_lid) + ".");
    }

    const auto& normal = mesh.face_normal_outward(face_id, cell_id);
    const auto projected = mesh.face_area(face_id) * normal.dot(d) / d2;
    if (projected > scalar_type{0})
    {
        return diffusivity * projected;
    }

    const auto stored_distance = mesh.face_cell_center_distance(face_id);
    const auto distance = stored_distance > scalar_type{0} ? stored_distance : std::sqrt(d2);
    return diffusivity * mesh.face_area(face_id) / distance;
}

template<class MeshType>
inline auto boundary_diffusion_coefficient(const MeshType& mesh, typename MeshType::local_ordinal_type face_lid,
    typename MeshType::local_ordinal_type cell_lid, typename MeshType::scalar_type diffusivity) ->
    typename MeshType::scalar_type
{
    using scalar_type = typename MeshType::scalar_type;

    const auto face_id = query_face_id(mesh, face_lid);
    const auto cell_id = query_cell_id(mesh, cell_lid);
    const auto d = mesh.face_centroid(face_id) - mesh.cell_centroid(cell_id);
    const auto d2 = d.dot(d);
    if (d2 <= scalar_type{0})
    {
        return scalar_type{};
    }

    const auto& normal = mesh.face_normal_outward(face_id, cell_id);
    const auto projected = mesh.face_area(face_id) * normal.dot(d) / d2;
    if (projected > scalar_type{0})
    {
        return diffusivity * projected;
    }

    const auto distance = mesh.cell_to_face_distance(face_id, cell_id);
    return distance > scalar_type{0} ? diffusivity * mesh.face_area(face_id) / distance : scalar_type{};
}

template<class VectorType> inline auto pressure_area_projection(const VectorType& area, const VectorType& delta)
{
    using Scalar = decltype(area.dot(delta));
    const auto projection = area.dot(delta);
    const auto magnitude = std::abs(area.x * delta.x) + std::abs(area.y * delta.y) + std::abs(area.z * delta.z);
    if (std::abs(projection) > 8 * std::numeric_limits<Scalar>::epsilon() * magnitude && std::isnormal(magnitude))
        return projection;

    // An error-free expansion retains the separate products even when
    // a small component lies between two exactly opposing rounded products.
    std::array<double, 6> expansion{};
    std::size_t terms = 0;
    const auto append = [&](double operand)
    {
        std::size_t kept = 0;
        for (std::size_t i = 0; i < terms; ++i)
        {
            const double entry = expansion[i];
            const double next = operand + entry;
            const double residual =
                std::abs(operand) >= std::abs(entry) ? (operand - next) + entry : (entry - next) + operand;
            if (residual != 0.)
                expansion[kept++] = residual;
            operand = next;
        }
        if (operand != 0.)
            expansion[kept++] = operand;
        terms = kept;
    };
    int largest_exponent = std::numeric_limits<int>::min();
    bool rescale = false;
    for (std::size_t axis = 0; axis < 3; ++axis)
    {
        const double a = area.component(axis), d = delta.component(axis);
        if (!std::isfinite(a) || !std::isfinite(d))
            return projection;
        if (a == 0. || d == 0.)
            continue;
        largest_exponent = std::max(largest_exponent, std::ilogb(a) + std::ilogb(d));
        const double product = a * d;
        rescale |= std::abs(product) < 0x1p-968 || !std::isfinite(product);
    }
    if (largest_exponent == std::numeric_limits<int>::min())
        return Scalar{};
    const int scale = (!std::isfinite(magnitude) || (rescale && largest_exponent < -968)) ? largest_exponent : 0;
    for (std::size_t axis = 0; axis < 3; ++axis)
    {
        const double a = area.component(axis), d = delta.component(axis);
        if (a == 0. || d == 0.)
            continue;
        if (scale == 0)
        {
            const double high = a * d;
            append(high);
            append(std::fma(a, d, -high));
        }
        else
        {
            int a_exponent, d_exponent;
            const double left = std::frexp(a, &a_exponent), right = std::frexp(d, &d_exponent);
            const double high = left * right;
            const int exponent = a_exponent + d_exponent - scale;
            append(std::scalbn(high, exponent));
            append(std::scalbn(std::fma(left, right, -high), exponent));
        }
    }
    double result = 0.;
    for (std::size_t i = 0; i < terms; ++i)
        result += expansion[i];
    return static_cast<Scalar>(std::scalbn(result, scale));
}

template<class MeshType>
inline auto interior_pressure_coefficient(const MeshType& mesh, typename MeshType::local_ordinal_type face_lid,
    typename MeshType::local_ordinal_type cell_lid, typename MeshType::local_ordinal_type other_lid) ->
    typename MeshType::scalar_type
{
    using scalar_type = typename MeshType::scalar_type;

    const auto face_id = query_face_id(mesh, face_lid);
    const auto cell_id = query_cell_id(mesh, cell_lid);
    const auto d = mesh.cell_center_vector(face_id, cell_id);
    const auto d2 = d.dot(d);
    if (d2 <= scalar_type{0})
    {
        throw std::runtime_error("Cannot assemble diffusion across coincident cells " + std::to_string(cell_lid) +
                                 " and " + std::to_string(other_lid) + ".");
    }

    const auto area_vector = mesh.face_area_vector_outward(face_id, cell_id);
    if (const auto projection = pressure_area_projection(area_vector, d); projection > scalar_type{0})
    {
        return area_vector.dot(area_vector) / projection;
    }

    const auto stored_distance = mesh.face_cell_center_distance(face_id);
    const auto distance = stored_distance > scalar_type{0} ? stored_distance : std::sqrt(d2);
    return mesh.face_area(face_id) / distance;
}

template<class MeshType>
inline auto boundary_pressure_coefficient(const MeshType& mesh, typename MeshType::local_ordinal_type face_lid,
    typename MeshType::local_ordinal_type cell_lid) -> typename MeshType::scalar_type
{
    using scalar_type = typename MeshType::scalar_type;

    const auto face_id = query_face_id(mesh, face_lid);
    const auto cell_id = query_cell_id(mesh, cell_lid);
    const auto d = mesh.face_centroid(face_id) - mesh.cell_centroid(cell_id);
    if (d.dot(d) <= scalar_type{0})
    {
        return scalar_type{};
    }

    const auto area_vector = mesh.face_area_vector_outward(face_id, cell_id);
    if (const auto projection = pressure_area_projection(area_vector, d); projection > scalar_type{0})
    {
        return area_vector.dot(area_vector) / projection;
    }

    const auto distance = mesh.cell_to_face_distance(face_id, cell_id);
    return distance > scalar_type{0} ? mesh.face_area(face_id) / distance : scalar_type{};
}

template<class MeshType>
inline auto robin_boundary_weight(const MeshType& mesh, typename MeshType::local_ordinal_type face_lid,
    typename MeshType::local_ordinal_type cell_lid, typename MeshType::scalar_type coefficient) ->
    typename MeshType::scalar_type
{
    if (!std::isfinite(coefficient) || coefficient < 0)
        throw std::invalid_argument("Robin coefficient must be finite and non-negative.");
    if (coefficient == 0)
        return 0;
    const auto inverse_distance =
        boundary_diffusion_coefficient(mesh, face_lid, cell_lid, typename MeshType::scalar_type{1}) /
        mesh.face_area(query_face_id(mesh, face_lid));
    return coefficient / (coefficient + inverse_distance);
}
} // namespace SimpleFluid::FVM::detail
