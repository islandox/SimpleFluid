/**
 * @file SchurPreconditioner.hh
 * @brief Private block triangular preconditioner layout.
 */

#pragma once

#include "dataclass/TpetraTypes.hh"

#include <Ifpack2_Preconditioner.hpp>
#include <MueLu_TpetraOperator.hpp>
#include <Teuchos_RCP.hpp>

#include <array>
#include <cstddef>

namespace SimpleFluid::detail
{

/** @brief Block-triangular preconditioner using one reusable application workspace. */
template<TpetraTypePack Pack> class CoupledSchurPreconditioner final : public Pack::operator_type
{
public:
    using map_type = typename Pack::map_type;
    using matrix_type = typename Pack::matrix_type;
    using multi_vector_type = typename Pack::multi_vector_type;
    using operator_type = typename Pack::operator_type;
    using scalar_type = typename Pack::scalar_type;
    using momentum_preconditioner_type = Ifpack2::Preconditioner<scalar_type, typename Pack::local_ordinal_type,
        typename Pack::global_ordinal_type, typename Pack::node_type>;
    using pressure_preconditioner_type = MueLu::TpetraOperator<scalar_type, typename Pack::local_ordinal_type,
        typename Pack::global_ordinal_type, typename Pack::node_type>;

    CoupledSchurPreconditioner(Teuchos::RCP<const map_type> coupled_map, Teuchos::RCP<const map_type> cell_map,
        Teuchos::RCP<const matrix_type> momentum, std::array<Teuchos::RCP<matrix_type>, 3> gradient,
        Teuchos::RCP<matrix_type> schur);

    /**
     * @brief Test whether new numeric operators share the cached graphs.
     */
    bool is_compatible(const Teuchos::RCP<const matrix_type>& momentum,
        const std::array<Teuchos::RCP<matrix_type>, 3>& gradient, const Teuchos::RCP<matrix_type>& schur) const;

    /**
     * @brief Refresh numeric preconditioner state while retaining setup.
     * @throws std::invalid_argument if an operator graph changed.
     */
    void update(Teuchos::RCP<const matrix_type> momentum, std::array<Teuchos::RCP<matrix_type>, 3> gradient,
        Teuchos::RCP<matrix_type> schur);

    /** @brief Number of scratch-storage shapes allocated so far. */
    size_t scratch_allocations() const noexcept { return d_scratch_allocations; }

    Teuchos::RCP<const map_type> getDomainMap() const override { return d_coupled_map; }

    Teuchos::RCP<const map_type> getRangeMap() const override { return d_coupled_map; }

    /**
     * @brief Apply @f$Y \leftarrow \beta Y + \alpha M^{-1}X@f$.
     * @param mode Transpose mode; only `Teuchos::NO_TRANS` is supported.
     * @throws std::invalid_argument If a transpose application is requested.
     */
    void apply(const multi_vector_type& input, multi_vector_type& output, Teuchos::ETransp mode = Teuchos::NO_TRANS,
        scalar_type alpha = scalar_type{1}, scalar_type beta = scalar_type{0}) const override;

private:
    static bool same_graph(const matrix_type& lhs, const matrix_type& rhs);

    void ensure_scratch(size_t num_vectors) const;

    Teuchos::RCP<const map_type> d_coupled_map;
    Teuchos::RCP<const map_type> d_cell_map;
    Teuchos::RCP<const matrix_type> d_momentum;
    std::array<Teuchos::RCP<matrix_type>, 3> d_gradient;
    Teuchos::RCP<matrix_type> d_schur;
    Teuchos::RCP<momentum_preconditioner_type> d_momentum_preconditioner;
    Teuchos::RCP<pressure_preconditioner_type> d_pressure_preconditioner;
    mutable Teuchos::RCP<multi_vector_type> d_pressure_rhs;
    mutable Teuchos::RCP<multi_vector_type> d_pressure_solution;
    mutable Teuchos::RCP<multi_vector_type> d_velocity_rhs;
    mutable Teuchos::RCP<multi_vector_type> d_velocity_solution;
    mutable Teuchos::RCP<multi_vector_type> d_gradient_value;
    mutable Teuchos::RCP<multi_vector_type> d_result;
    mutable size_t d_scratch_num_vectors = 0;
    mutable size_t d_scratch_allocations = 0;
};

} // namespace SimpleFluid::detail
