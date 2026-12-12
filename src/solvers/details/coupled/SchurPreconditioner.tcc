/**
 * @file SchurPreconditioner.tcc
 * @brief Block triangular application and numeric preconditioner refresh.
 */

#include "solvers/details/coupled/SchurPreconditioner.hh"

#include <Ifpack2_Factory.hpp>
#include <Kokkos_Core.hpp>
#include <MueLu_CreateTpetraPreconditioner.hpp>
#include <Teuchos_ParameterList.hpp>
#include <Tpetra_Access.hpp>

#include <stdexcept>
#include <utility>

namespace SimpleFluid::detail
{

template<TpetraTypePack Pack>
CoupledSchurPreconditioner<Pack>::CoupledSchurPreconditioner(
    Teuchos::RCP<const map_type> coupled_map, Teuchos::RCP<const map_type> cell_map,
    Teuchos::RCP<const matrix_type> momentum, std::array<Teuchos::RCP<matrix_type>, 3> gradient,
    Teuchos::RCP<matrix_type> schur)
    : d_coupled_map(std::move(coupled_map)), d_cell_map(std::move(cell_map)), d_momentum(std::move(momentum)),
      d_gradient(std::move(gradient)), d_schur(std::move(schur))
{
    Teuchos::ParameterList momentum_parameters;
    momentum_parameters.set("relaxation: type", "Jacobi");
    momentum_parameters.set("relaxation: sweeps", 1);
    d_momentum_preconditioner = Ifpack2::Factory::create("RELAXATION", d_momentum);
    d_momentum_preconditioner->setParameters(momentum_parameters);
    d_momentum_preconditioner->initialize();
    d_momentum_preconditioner->compute();

    Teuchos::ParameterList pressure_parameters;
    pressure_parameters.set("verbosity", "none");
    pressure_parameters.set("coarse: max size", 64);
    pressure_parameters.set("smoother: type", "RELAXATION");
    // Extended Schur stencils contain positive second-neighbor terms whose modes
    // undamped Jacobi can amplify; use forward/backward pressure relaxation.
    pressure_parameters.sublist("smoother: params").set("relaxation: type", "Symmetric Gauss-Seidel");
    pressure_parameters.set("coarse: type", "RELAXATION");
    // Keep the transfer operators, but rebuild coarse coefficients and
    // smoother diagonals when the Schur values change. MueLu's "full"
    // mode retains both and would apply stale numeric preconditioning.
    pressure_parameters.set("reuse: type", "RP");
    pressure_parameters.sublist("coarse: params").set("relaxation: type", "Symmetric Gauss-Seidel");
    pressure_parameters.sublist("coarse: params").set("relaxation: sweeps", 4);
    Teuchos::RCP<operator_type> pressure_operator = d_schur;
    d_pressure_preconditioner = MueLu::CreateTpetraPreconditioner(pressure_operator, pressure_parameters);
}

template<TpetraTypePack Pack>
bool CoupledSchurPreconditioner<Pack>::is_compatible(const Teuchos::RCP<const matrix_type>& momentum,
    const std::array<Teuchos::RCP<matrix_type>, 3>& gradient, const Teuchos::RCP<matrix_type>& schur) const
{
    if (momentum.is_null() || schur.is_null() || momentum.getRawPtr() != d_momentum.getRawPtr() ||
        !same_graph(*d_momentum, *momentum) || !same_graph(*d_schur, *schur))
    {
        return false;
    }
    for (size_t component = 0; component < d_gradient.size(); ++component)
    {
        if (gradient[component].is_null() || !same_graph(*d_gradient[component], *gradient[component]))
        {
            return false;
        }
    }
    return true;
}

template<TpetraTypePack Pack>
void CoupledSchurPreconditioner<Pack>::update(Teuchos::RCP<const matrix_type> momentum,
    std::array<Teuchos::RCP<matrix_type>, 3> gradient, Teuchos::RCP<matrix_type> schur)
{
    if (!is_compatible(momentum, gradient, schur))
    {
        throw std::invalid_argument("CoupledSchurPreconditioner cannot reuse changed operator graphs.");
    }

    d_momentum_preconditioner->compute();
    MueLu::ReuseTpetraPreconditioner(schur, *d_pressure_preconditioner);
    d_momentum = std::move(momentum);
    d_gradient = std::move(gradient);
    d_schur = std::move(schur);
}

template<TpetraTypePack Pack>
void CoupledSchurPreconditioner<Pack>::apply(const multi_vector_type& input, multi_vector_type& output,
    Teuchos::ETransp mode, scalar_type alpha, scalar_type beta) const
{
    if (mode != Teuchos::NO_TRANS)
    {
        throw std::invalid_argument("CoupledSchurPreconditioner does not support transpose apply.");
    }

    const auto num_vectors = input.getNumVectors();
    ensure_scratch(num_vectors);
    auto& pressure_rhs = *d_pressure_rhs;
    auto& pressure_solution = *d_pressure_solution;
    auto& velocity_rhs = *d_velocity_rhs;
    auto& velocity_solution = *d_velocity_solution;
    auto& gradient_value = *d_gradient_value;
    auto& result = *d_result;

    const auto local_cells = d_cell_map->getLocalNumElements();
    const auto packed_entries = local_cells * num_vectors;
    using execution_space = typename Pack::execution_space;
    using range_policy = Kokkos::RangePolicy<execution_space, Kokkos::IndexType<size_t>>;
    {
        const auto input_view = input.getLocalViewDevice(Tpetra::Access::ReadOnly);
        const auto pressure_rhs_view = pressure_rhs.getLocalViewDevice(Tpetra::Access::OverwriteAll);
        const auto velocity_rhs_view = velocity_rhs.getLocalViewDevice(Tpetra::Access::OverwriteAll);
        Kokkos::parallel_for(
            "SimpleFluid::CoupledSchurPreconditioner::pack", range_policy(0, packed_entries),
            KOKKOS_LAMBDA(const size_t packed) {
                const auto cell = packed / num_vectors;
                const auto vector = packed % num_vectors;
                pressure_rhs_view(cell, vector) = input_view(4 * cell + 3, vector);
                for (size_t component = 0; component < 3; ++component)
                {
                    velocity_rhs_view(cell, 3 * vector + component) = input_view(4 * cell + component, vector);
                }
            });
    }

    d_pressure_preconditioner->apply(pressure_rhs, pressure_solution);

    for (size_t component = 0; component < d_gradient.size(); ++component)
    {
        gradient_value.putScalar(scalar_type{});
        d_gradient[component]->apply(pressure_solution, gradient_value);
        const auto gradient_view = gradient_value.getLocalViewDevice(Tpetra::Access::ReadOnly);
        const auto velocity_update_view = velocity_rhs.getLocalViewDevice(Tpetra::Access::ReadWrite);
        Kokkos::parallel_for(
            "SimpleFluid::CoupledSchurPreconditioner::gradient_update", range_policy(0, packed_entries),
            KOKKOS_LAMBDA(const size_t packed) {
                const auto cell = packed / num_vectors;
                const auto vector = packed % num_vectors;
                velocity_update_view(cell, 3 * vector + component) -= gradient_view(cell, vector);
            });
    }

    d_momentum_preconditioner->apply(velocity_rhs, velocity_solution);

    {
        const auto result_view = result.getLocalViewDevice(Tpetra::Access::OverwriteAll);
        const auto pressure_view = pressure_solution.getLocalViewDevice(Tpetra::Access::ReadOnly);
        const auto velocity_view = velocity_solution.getLocalViewDevice(Tpetra::Access::ReadOnly);
        Kokkos::parallel_for(
            "SimpleFluid::CoupledSchurPreconditioner::unpack", range_policy(0, packed_entries),
            KOKKOS_LAMBDA(const size_t packed) {
                const auto cell = packed / num_vectors;
                const auto vector = packed % num_vectors;
                for (size_t component = 0; component < 3; ++component)
                {
                    result_view(4 * cell + component, vector) = velocity_view(cell, 3 * vector + component);
                }
                result_view(4 * cell + 3, vector) = pressure_view(cell, vector);
            });
    }

    output.update(alpha, result, beta);
}

template<TpetraTypePack Pack>
bool CoupledSchurPreconditioner<Pack>::same_graph(const matrix_type& lhs, const matrix_type& rhs)
{
    return lhs.isFillComplete() && rhs.isFillComplete() && lhs.getCrsGraph()->isIdenticalTo(*rhs.getCrsGraph());
}

template<TpetraTypePack Pack>
void CoupledSchurPreconditioner<Pack>::ensure_scratch(size_t num_vectors) const
{
    if (num_vectors == d_scratch_num_vectors && !d_pressure_rhs.is_null())
    {
        return;
    }

    d_pressure_rhs = Teuchos::rcp(new multi_vector_type(d_cell_map, num_vectors, true));
    d_pressure_solution = Teuchos::rcp(new multi_vector_type(d_cell_map, num_vectors, true));
    d_velocity_rhs = Teuchos::rcp(new multi_vector_type(d_cell_map, 3 * num_vectors, true));
    d_velocity_solution = Teuchos::rcp(new multi_vector_type(d_cell_map, 3 * num_vectors, true));
    d_gradient_value = Teuchos::rcp(new multi_vector_type(d_cell_map, num_vectors, true));
    d_result = Teuchos::rcp(new multi_vector_type(d_coupled_map, num_vectors, true));
    d_scratch_num_vectors = num_vectors;
    ++d_scratch_allocations;
}

} // namespace SimpleFluid::detail
