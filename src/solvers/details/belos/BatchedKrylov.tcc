/** @file BatchedKrylov.tcc
 * @brief Shared storage, active column indices and recurrence operations for batched Krylov passes.
 */
#include "solvers/details/belos/BatchedKrylov.hh"

#include <Teuchos_Range1D.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <type_traits>
#include <vector>

namespace SimpleFluid
{

namespace
{

template<TpetraTypePack Pack>
void add_scaled_column(typename Pack::multi_vector_type& dst, std::size_t dst_col,
    const typename Pack::multi_vector_type& src, std::size_t src_col,
    typename Teuchos::ScalarTraits<typename Pack::scalar_type>::magnitudeType scale)
{
    using scalar_type = typename Pack::scalar_type;
    const auto dst_vals = dst.getDataNonConst(dst_col);
    const auto src_vals = src.getData(src_col);
    const auto factor = static_cast<scalar_type>(scale);
    for (std::size_t row = 0; row < dst_vals.size(); ++row)
    {
        dst_vals[row] += factor * src_vals[row];
    }
}

template<TpetraTypePack Pack>
void copy_column(typename Pack::multi_vector_type& dst, std::size_t dst_col,
    const typename Pack::multi_vector_type& src, std::size_t src_col)
{
    const auto src_vals = src.getData(src_col);
    auto dst_vals = dst.getDataNonConst(dst_col);
    std::copy(src_vals.begin(), src_vals.end(), dst_vals.begin());
}

template<TpetraTypePack Pack>
Teuchos::RCP<typename Pack::multi_vector_type> contiguous_active_view(
    const Teuchos::RCP<typename Pack::multi_vector_type>& storage, std::size_t active_count)
{
    if (active_count == storage->getNumVectors())
    {
        return storage;
    }
    return storage->subViewNonConst(Teuchos::Range1D(0, static_cast<int>(active_count) - 1));
}

template<TpetraTypePack Pack> BatchedPassResult<Pack> make_batched_pass_result(std::size_t width)
{
    BatchedPassResult<Pack> result;
    result.column_iterations.assign(width, 0);
    result.column_converged.assign(width, false);
    result.column_broken_down.assign(width, false);
    return result;
}

template<TpetraTypePack Pack>
BatchedKrylovColumns<Pack>::BatchedKrylovColumns(multi_vector_type& solution, BatchedPassResult<Pack>& result)
    : solution(solution), result(result)
{
}

template<TpetraTypePack Pack>
void BatchedKrylovColumns<Pack>::select(
    const Teuchos::Array<magnitude_type>& initial_norms,
    const std::vector<magnitude_type>& pass_bounds,
    std::vector<magnitude_type>* scaled_norms)
{
    const auto width = static_cast<std::size_t>(initial_norms.size());
    original.reserve(width);
    scales.reserve(width);
    bounds.reserve(width);
    if (scaled_norms != nullptr)
    {
        scaled_norms->reserve(width);
    }

    for (std::size_t col = 0; col < width; ++col)
    {
        if (!std::isfinite(initial_norms[col]))
        {
            result.column_broken_down[col] = true;
            continue;
        }
        if (initial_norms[col] <= pass_bounds[col])
        {
            result.column_converged[col] = true;
            continue;
        }
        int exp = 0;
        if constexpr (std::is_floating_point_v<magnitude_type>)
        {
            (void) std::frexp(initial_norms[col], &exp);
        }
        const magnitude_type scale = (std::abs(exp) > 30) ? std::ldexp(magnitude_type{1}, exp) : magnitude_type{1};
        original.push_back(col);
        scales.push_back(scale);
        bounds.push_back(pass_bounds[col] / scale);
        if (scaled_norms != nullptr)
        {
            scaled_norms->push_back(initial_norms[col] / scale);
        }
    }
    count = original.size();
}

template<TpetraTypePack Pack>
void BatchedKrylovColumns<Pack>::copy(std::size_t dst, std::size_t src)
{
    original[dst] = original[src];
    scales[dst] = scales[src];
    bounds[dst] = bounds[src];
}

template<TpetraTypePack Pack>
void BatchedKrylovColumns<Pack>::publish(std::size_t active, const multi_vector_type& correction, int iteration)
{
    const auto col = original[active];
    add_scaled_column<Pack>(solution, col, correction, active, scales[active]);
    result.column_iterations[col] = iteration;
}

template<TpetraTypePack Pack>
void BatchedKrylovColumns<Pack>::publish_converged(
    std::size_t active, const multi_vector_type& correction, int iteration)
{
    publish(active, correction, iteration);
    result.column_converged[original[active]] = true;
}

template<TpetraTypePack Pack>
void BatchedKrylovColumns<Pack>::publish_breakdown(
    std::size_t active, const multi_vector_type& correction, int iteration)
{
    publish(active, correction, iteration);
    result.column_broken_down[original[active]] = true;
}

// Keep the surviving columns in order and move only those whose indices change.
template<typename MoveColumn>
std::size_t compact_batched_columns(std::size_t count, const std::vector<bool>& keep, MoveColumn move_column)
{
    std::size_t dst = 0;
    for (std::size_t src = 0; src < count; ++src)
    {
        if (!keep[src])
        {
            continue;
        }
        if (dst != src)
        {
            move_column(dst, src);
        }
        ++dst;
    }
    return dst;
}

} // namespace

} // namespace SimpleFluid
