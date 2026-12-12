/** @file BatchedKrylov.hh
 * @brief Shared storage, active column indices and recurrence operations for batched Krylov passes.
 */
#pragma once

#include "dataclass/TpetraTypes.hh"

#include <Teuchos_Array.hpp>
#include <Teuchos_RCP.hpp>
#include <Teuchos_ScalarTraits.hpp>

#include <cstddef>
#include <vector>

namespace SimpleFluid
{

namespace
{

template<TpetraTypePack Pack> struct BatchedPassResult
{
    std::vector<int> column_iterations;
    std::vector<bool> column_converged;
    std::vector<bool> column_broken_down;
    int batch_iterations = 0;
};

template<TpetraTypePack Pack>
void add_scaled_column(typename Pack::multi_vector_type& dst, std::size_t dst_col,
    const typename Pack::multi_vector_type& src, std::size_t src_col,
    typename Teuchos::ScalarTraits<typename Pack::scalar_type>::magnitudeType scale);

template<TpetraTypePack Pack>
void copy_column(typename Pack::multi_vector_type& dst, std::size_t dst_col,
    const typename Pack::multi_vector_type& src, std::size_t src_col);

template<TpetraTypePack Pack>
Teuchos::RCP<typename Pack::multi_vector_type> contiguous_active_view(
    const Teuchos::RCP<typename Pack::multi_vector_type>& storage, std::size_t active_count);

template<TpetraTypePack Pack>
BatchedPassResult<Pack> make_batched_pass_result(std::size_t width);

template<TpetraTypePack Pack> struct BatchedKrylovColumns
{
    using scalar_type = typename Pack::scalar_type;
    using multi_vector_type = typename Pack::multi_vector_type;
    using magnitude_type = typename Teuchos::ScalarTraits<scalar_type>::magnitudeType;

    BatchedKrylovColumns(multi_vector_type& solution, BatchedPassResult<Pack>& result);

    void select(const Teuchos::Array<magnitude_type>& initial_norms, const std::vector<magnitude_type>& pass_bounds,
        std::vector<magnitude_type>* scaled_norms = nullptr);
    void copy(std::size_t dst, std::size_t src);
    void publish(std::size_t active, const multi_vector_type& correction, int iteration);
    void publish_converged(std::size_t active, const multi_vector_type& correction, int iteration);
    void publish_breakdown(std::size_t active, const multi_vector_type& correction, int iteration);

    multi_vector_type& solution;
    BatchedPassResult<Pack>& result;
    std::vector<std::size_t> original;
    std::vector<magnitude_type> scales;
    std::vector<magnitude_type> bounds;
    std::size_t count = 0;
};

template<typename MoveColumn>
std::size_t compact_batched_columns(std::size_t count, const std::vector<bool>& keep, MoveColumn move_column);

template<TpetraTypePack Pack>
BatchedPassResult<Pack> run_batched_pcg_pass(const Teuchos::RCP<const typename Pack::operator_type>& op,
    const Teuchos::RCP<const typename Pack::operator_type>& preconditioner,
    const typename Pack::multi_vector_type& pass_r0, typename Pack::multi_vector_type& pass_sol,
    const std::vector<typename Teuchos::ScalarTraits<typename Pack::scalar_type>::magnitudeType>& bounds,
    int max_iters);

template<TpetraTypePack Pack>
BatchedPassResult<Pack> run_batched_bicgstab_pass(const Teuchos::RCP<const typename Pack::operator_type>& op,
    const Teuchos::RCP<const typename Pack::operator_type>& preconditioner,
    const typename Pack::multi_vector_type& pass_r0, typename Pack::multi_vector_type& pass_sol,
    const std::vector<typename Teuchos::ScalarTraits<typename Pack::scalar_type>::magnitudeType>& bounds,
    int max_iters);

} // namespace

} // namespace SimpleFluid
