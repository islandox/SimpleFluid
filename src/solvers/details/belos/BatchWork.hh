/** @file BatchWork.hh
 * @brief Private operator counters and timings shared by batched solver implementations.
 */
#pragma once

#include "dataclass/LinearSolverOptions.hh"
#include "dataclass/TpetraTypes.hh"

#include <Teuchos_BLAS_types.hpp>
#include <Teuchos_RCP.hpp>
#include <Teuchos_ScalarTraits.hpp>

#include <chrono>
#include <cstddef>

namespace SimpleFluid
{

namespace
{

template<TpetraTypePack Pack>
class CountingLinearOperator final : public Pack::operator_type
{
public:
    using scalar_type = typename Pack::scalar_type;
    using multi_vector_type = typename Pack::multi_vector_type;
    using operator_type = typename Pack::operator_type;
    using map_type = typename Pack::map_type;

    explicit CountingLinearOperator(Teuchos::RCP<const operator_type> target);
    void set_target(Teuchos::RCP<const operator_type> target);

    Teuchos::RCP<const map_type> getDomainMap() const override;
    Teuchos::RCP<const map_type> getRangeMap() const override;
    bool hasTransposeApply() const override;
    void apply(
        const multi_vector_type& input,
        multi_vector_type& output,
        Teuchos::ETransp mode = Teuchos::NO_TRANS,
        scalar_type alpha = Teuchos::ScalarTraits<scalar_type>::one(),
        scalar_type beta = Teuchos::ScalarTraits<scalar_type>::zero()) const override;

    std::size_t calls() const noexcept { return d_calls; }
    std::size_t column_applies() const noexcept { return d_column_applies; }
    std::size_t max_batch_width() const noexcept { return d_max_batch_width; }

private:
    Teuchos::RCP<const operator_type> d_target;
    mutable std::size_t d_calls = 0;
    mutable std::size_t d_column_applies = 0;
    mutable std::size_t d_max_batch_width = 0;
};

double elapsed_seconds(std::chrono::steady_clock::time_point start) noexcept;

template<TpetraTypePack Pack>
void record_batch_work(LinearSolveStatistics& result, int iterations, std::size_t preconditioner_builds,
    const CountingLinearOperator<Pack>& counting_op, const LinearSolveTimings& timings);

} // namespace

} // namespace SimpleFluid
