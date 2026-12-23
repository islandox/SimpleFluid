/** @file LinearSolverOptionAgreement.hh
 * @brief Rank agreement for linear controls after collective local validation.
 */
#pragma once

#include "dataclass/LinearSolverOptions.hh"
#include "equations/CollectiveValidation.hh"

#include <array>
#include <cstddef>
#include <string>
#include <string_view>

namespace SimpleFluid::collective_detail
{

// Keep batch controls separate. Some drivers need them only after all ranks
// have selected a multi-RHS solve.
template<class MeshType>
void require_uniform_batch_options(
    const MeshType& mesh, const LinearSolverOptions& options, std::string_view width, std::string_view policy)
{
    require_uniform_value(mesh, options.max_batch_width, width);
    require_uniform_value(mesh, static_cast<int>(options.multi_rhs_policy), policy);
}

// Each caller selects a fixed sequence, independent of rank-local option values.
// Native QBMM has already agreed the absolute tolerance at transport setup.
// Wall distance historically leaves backend agreement to the diffusion solve.
enum class LinearOptionSet
{
    Scalar,
    NativeQbmm,
    WallDistance,
    ReactingTransport
};

template<LinearOptionSet Set = LinearOptionSet::Scalar, class MeshType>
void require_uniform_linear_options(const MeshType& mesh, const LinearSolverOptions& options, std::string_view prefix)
{
    constexpr bool reacting = Set == LinearOptionSet::ReactingTransport;
    const auto require = [&](auto value, std::string_view suffix)
    {
        if constexpr (reacting)
            require_uniform_value(mesh, value, prefix);
        else
            require_uniform_value(mesh, value, [&] { return std::string(prefix).append(suffix); });
    };
    const auto require_backend = [&]
    {
        if constexpr (Set != LinearOptionSet::WallDistance)
            require(static_cast<int>(options.backend), " linear backend");
        require(static_cast<int>(options.preconditioner), " preconditioner");
    };

    // The reacting transport setter checks the backend first and the
    // absolute tolerance last, after batch selection.
    if constexpr (reacting)
        require_backend();
    constexpr auto iteration_label = Set == LinearOptionSet::WallDistance ? " maximum iterations"
                                     : Set == LinearOptionSet::NativeQbmm ? " iteration budget"
                                                                          : " linear iteration limit";
    require(options.max_iterations, iteration_label);
    require(options.tolerance, " linear tolerance");
    if constexpr (Set == LinearOptionSet::Scalar)
        require(options.absolute_tolerance, " absolute linear tolerance");
    require(options.verbosity, " linear verbosity");
    if constexpr (!reacting)
        require_backend();
    require(static_cast<int>(options.reuse_preconditioner), " preconditioner reuse");
    if constexpr (reacting)
    {
        require_uniform_batch_options(mesh, options, prefix, prefix);
        require_uniform_value(mesh, options.absolute_tolerance, prefix);
    }
}

// Momentum and projection pack these six controls into one pair of reductions.
// Projection adds the method, absolute tolerance and gradient scheme.
template<class... Extra> constexpr auto linear_controls(const LinearSolverOptions& options, Extra... extra)
{
    return std::array<double, 6 + sizeof...(Extra)>{static_cast<double>(options.max_iterations), options.tolerance,
        static_cast<double>(options.verbosity), static_cast<double>(options.backend),
        static_cast<double>(options.preconditioner), static_cast<double>(options.reuse_preconditioner),
        static_cast<double>(extra)...};
}

template<class Value, std::size_t Count>
bool uniform_controls(const Teuchos::Comm<int>& comm, const std::array<Value, Count>& local)
{
    std::array<Value, Count> minimum{}, maximum{};
    Teuchos::reduceAll(comm, Teuchos::REDUCE_MIN, static_cast<int>(Count), local.data(), minimum.data());
    Teuchos::reduceAll(comm, Teuchos::REDUCE_MAX, static_cast<int>(Count), local.data(), maximum.data());
    return minimum == maximum;
}

} // namespace SimpleFluid::collective_detail
