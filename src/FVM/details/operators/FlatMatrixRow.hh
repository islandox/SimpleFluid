/** @file FlatMatrixRow.hh
 * @brief Direct-slot sparse row scratch storage for assembly.
 */
#pragma once

#include <algorithm>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace SimpleFluid::FVM::detail
{
/**
 * @brief Reusable direct-slot scratch storage for one sparse matrix row.
 *
 * A single overlap-sized column-to-slot table makes both first insertion and
 * repeated accumulation constant time.  `clear()` invalidates only the
 * columns used by the preceding row, while the compact column and value
 * buffers retain their capacity.  After growing to the widest encountered
 * row, assembly performs no per-row allocations.  The buffers can be passed
 * directly to Tpetra, avoiding hash nodes, sorting, and map-to-array copies.
 *
 * @tparam LocalOrdinal Local ordinal type.
 * @tparam Scalar Matrix scalar type.
 */
template<class LocalOrdinal, class Scalar> class FlatMatrixRow
{
public:
    /**
     * @param num_local_columns Number of columns in the overlap map.
     * @param capacity Expected maximum row width.
     */
    explicit FlatMatrixRow(size_t num_local_columns, size_t capacity = 0);

    /** @brief Remove row entries while retaining all allocated storage. */
    void clear() noexcept;

    /** @brief Ensure a column is present with an initial zero value. */
    void ensure(LocalOrdinal column) { (void) find_or_insert(column); }

    /** @brief Accumulate a coefficient through its direct row slot. */
    void add(LocalOrdinal column, Scalar value) { d_values[find_or_insert(column)] += value; }

    /** @brief Assign a coefficient through its direct row slot. */
    void set(LocalOrdinal column, Scalar value) { d_values[find_or_insert(column)] = value; }

    /** @brief Assign the same value to every stored coefficient. */
    void fill(Scalar value) { std::fill(d_values.begin(), d_values.end(), value); }

    [[nodiscard]] size_t size() const noexcept { return d_columns.size(); }

    [[nodiscard]] const LocalOrdinal* column_data() const noexcept { return d_columns.data(); }

    [[nodiscard]] const Scalar* value_data() const noexcept { return d_values.data(); }

private:
    [[nodiscard]] size_t column_index(LocalOrdinal column) const;

    [[nodiscard]] size_t find_or_insert(LocalOrdinal column);

    std::vector<LocalOrdinal> d_columns;
    std::vector<Scalar> d_values;
    std::vector<size_t> d_column_slots;
};

/** @brief Accumulate a matrix entry through a direct row slot. */
template<class LocalOrdinal, class Scalar>
void add_matrix_entry(FlatMatrixRow<LocalOrdinal, Scalar>& row_values, LocalOrdinal column, Scalar value)
{
    row_values.add(column, value);
}

/**
 * @brief Accumulate a matrix entry into a legacy sparse row map.
 *
 * Non-transport assembly paths still use map staging. This overload keeps
 * their existing behavior while transport rows use FlatMatrixRow.
 */
template<class LocalOrdinal, class Scalar>
void add_matrix_entry(std::unordered_map<LocalOrdinal, Scalar>& row_values, LocalOrdinal column, Scalar value)
{
    row_values[column] += value;
}
} // namespace SimpleFluid::FVM::detail

#include "FVM/details/operators/FlatMatrixRow.ipp"
