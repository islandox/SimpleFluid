/** @file FlatMatrixRow.ipp
 * @brief Inline definitions for FlatMatrixRow.hh.
 */

namespace SimpleFluid::FVM::detail
{
template<class LocalOrdinal, class Scalar>
inline FlatMatrixRow<LocalOrdinal, Scalar>::FlatMatrixRow(size_t num_local_columns, size_t capacity)
    : d_column_slots(num_local_columns, std::numeric_limits<size_t>::max())
{
    d_columns.reserve(capacity);
    d_values.reserve(capacity);
}

template<class LocalOrdinal, class Scalar> inline void FlatMatrixRow<LocalOrdinal, Scalar>::clear() noexcept
{
    for (const auto column : d_columns)
    {
        d_column_slots[static_cast<size_t>(column)] = std::numeric_limits<size_t>::max();
    }
    d_columns.clear();
    d_values.clear();
}

template<class LocalOrdinal, class Scalar>
inline size_t FlatMatrixRow<LocalOrdinal, Scalar>::column_index(LocalOrdinal column) const
{
    if constexpr (std::numeric_limits<LocalOrdinal>::is_signed)
    {
        if (column < LocalOrdinal{})
        {
            throw std::out_of_range("transport matrix column is negative.");
        }
    }
    const auto index = static_cast<size_t>(column);
    if (index >= d_column_slots.size())
    {
        throw std::out_of_range("transport matrix column is outside the overlap map.");
    }
    return index;
}

template<class LocalOrdinal, class Scalar>
inline size_t FlatMatrixRow<LocalOrdinal, Scalar>::find_or_insert(LocalOrdinal column)
{
    const auto column_id = column_index(column);
    auto& position = d_column_slots[column_id];
    if (position == std::numeric_limits<size_t>::max())
    {
        const auto new_position = d_columns.size();
        d_columns.push_back(column);
        try
        {
            d_values.push_back(Scalar{});
        }
        catch (...)
        {
            d_columns.pop_back();
            throw;
        }
        position = new_position;
    }
    return position;
}
} // namespace SimpleFluid::FVM::detail
