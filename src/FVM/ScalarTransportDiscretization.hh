/**
 * @file ScalarTransportDiscretization.hh
 * @brief Shared temporal and convective policies for scalar transport.
 */

#pragma once

#include "FVM/details/TransportFieldSelection.hh"

#include <Teuchos_CommHelpers.hpp>

#include <algorithm>
#include <array>
#include <compare>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace SimpleFluid::FVM
{

/** @brief Storage selection; steady assembly omits storage before forming rows. */
enum class AssemblyMode { Transient, Steady };

/** @brief Temporal discretization used by an opt-in scalar transport step. */
enum class ScalarTimeScheme
{
    BackwardEuler,
    BDF2
};

/** @brief Convective reconstruction used by an opt-in scalar transport step. */
enum class ScalarConvectionScheme
{
    Upwind,
    BoundedLinearUpwind
};

/**
 * @brief Scalar transport discretization selection.
 *
 * Defaults reproduce the historical backward-Euler, first-order-upwind
 * assembly exactly. BDF2 requires a second, older solution field. Bounded
 * linear upwind retains the implicit upwind matrix and adds a limited,
 * conservative deferred correction to the right-hand side.
 */
struct ScalarTransportDiscretization
{
    ScalarTimeScheme time = ScalarTimeScheme::BackwardEuler;
    ScalarConvectionScheme convection = ScalarConvectionScheme::Upwind;
    AssemblyMode mode = AssemblyMode::Transient;

    bool operator==(const ScalarTransportDiscretization&) const = default;
    auto operator<=>(const ScalarTransportDiscretization&) const = default;
};

namespace detail
{

/** @brief Dimensionless coefficients for one scalar transient derivative. */
template<class Scalar> struct ScalarTransientCoefficients
{
    Scalar diagonal{};
    Scalar previous{};
    Scalar older{};
};

/** @brief Return backward-Euler or constant-step BDF2 coefficients. */
template<class Scalar>
constexpr ScalarTransientCoefficients<Scalar> scalar_transient_coefficients(ScalarTimeScheme scheme)
{
    switch (scheme)
    {
        case ScalarTimeScheme::BackwardEuler:
            return {Scalar{1}, Scalar{1}, Scalar{0}};
        case ScalarTimeScheme::BDF2:
            return {Scalar{3} / Scalar{2}, Scalar{2}, -Scalar{1} / Scalar{2}};
    }
    throw std::invalid_argument("Unknown scalar transport time scheme.");
}

/** @brief Stable tags used by collective policy validation. */
enum class ScalarTimeSchemeVote : int
{
    BackwardEuler = 0,
    BDF2 = 1,
    Invalid = 2
};

constexpr ScalarTimeSchemeVote scalar_time_scheme_vote(ScalarTimeScheme scheme) noexcept
{
    switch (scheme)
    {
        case ScalarTimeScheme::BackwardEuler:
            return ScalarTimeSchemeVote::BackwardEuler;
        case ScalarTimeScheme::BDF2:
            return ScalarTimeSchemeVote::BDF2;
    }
    return ScalarTimeSchemeVote::Invalid;
}

/** @brief Stable tags used by collective policy validation. */
enum class ScalarConvectionSchemeVote : int
{
    Upwind = 0,
    BoundedLinearUpwind = 1,
    Invalid = 2
};

constexpr ScalarConvectionSchemeVote scalar_convection_scheme_vote(ScalarConvectionScheme scheme) noexcept
{
    switch (scheme)
    {
        case ScalarConvectionScheme::Upwind:
            return ScalarConvectionSchemeVote::Upwind;
        case ScalarConvectionScheme::BoundedLinearUpwind:
            return ScalarConvectionSchemeVote::BoundedLinearUpwind;
    }
    return ScalarConvectionSchemeVote::Invalid;
}

/** Classify local policy and older-field selection without communication. */
inline std::array<int, 6> scalar_transport_discretization_state(
    ScalarTransportDiscretization discretization, TransportFieldSelection older_field_state) noexcept
{
    const auto time_state = std::to_underlying(scalar_time_scheme_vote(discretization.time));
    const auto convection_state = std::to_underlying(scalar_convection_scheme_vote(discretization.convection));
    const auto older = std::to_underlying(older_field_state);
    return {time_state, -time_state, convection_state, -convection_state, older, -older};
}

inline void report_scalar_transport_discretization_state(
    const std::array<int, 6>& global_state, std::string_view context)
{
    const auto prefix = std::string(context);
    if (static_cast<ScalarTimeSchemeVote>(global_state[0]) == ScalarTimeSchemeVote::Invalid)
    {
        throw std::invalid_argument(prefix + " received an unknown scalar time scheme.");
    }
    if (-global_state[1] != global_state[0])
    {
        throw std::invalid_argument(prefix + " requires every rank to use the same scalar "
                                             "time scheme.");
    }
    if (static_cast<ScalarConvectionSchemeVote>(global_state[2]) == ScalarConvectionSchemeVote::Invalid)
    {
        throw std::invalid_argument(prefix + " received an unknown scalar convection scheme.");
    }
    if (-global_state[3] != global_state[2])
    {
        throw std::invalid_argument(prefix + " requires every rank to use the same scalar "
                                             "convection scheme.");
    }
    if (-global_state[5] != global_state[4])
    {
        throw std::invalid_argument(prefix + " requires every rank to select the same category "
                                             "of older field.");
    }
    if (static_cast<TransportFieldSelection>(global_state[4]) == TransportFieldSelection::Invalid)
    {
        throw std::invalid_argument(prefix + " requires the older field on the transported-field "
                                             "mesh.");
    }
    if (static_cast<ScalarTimeSchemeVote>(global_state[0]) == ScalarTimeSchemeVote::BDF2 &&
        static_cast<TransportFieldSelection>(global_state[4]) != TransportFieldSelection::Present)
    {
        throw std::invalid_argument(prefix + " requires an older field for BDF2.");
    }
}

enum class AssemblyModeVote : int
{
    Transient = 0,
    Steady = 1,
    Invalid = 2
};

/** Collectively reject unknown or rank-inconsistent assembly modes. */
template<class MeshType>
void validate_assembly_mode(const MeshType& mesh, AssemblyMode mode)
{
    const auto vote = mode == AssemblyMode::Transient ? AssemblyModeVote::Transient
                      : mode == AssemblyMode::Steady  ? AssemblyModeVote::Steady
                                                      : AssemblyModeVote::Invalid;
    const auto code = std::to_underlying(vote);
    const std::array<int, 2> local{code, -code};
    auto global = local;
    Teuchos::reduceAll(*mesh.owned_cell_map()->getComm(), Teuchos::REDUCE_MAX, 2, local.data(), global.data());
    if (static_cast<AssemblyModeVote>(global[0]) == AssemblyModeVote::Invalid || global[0] != -global[1])
        throw std::invalid_argument("Assembly mode must be valid and identical on every rank.");
}

/** Collectively validate a policy and older-field selection. */
template<class MeshType>
void validate_scalar_transport_discretization(const MeshType& mesh, ScalarTransportDiscretization discretization,
    TransportFieldSelection older_field_state, std::string_view context)
{
    validate_assembly_mode(mesh, discretization.mode);
    const auto local_state = scalar_transport_discretization_state(discretization, older_field_state);
    auto global_state = local_state;
    const auto communicator = mesh.owned_cell_map()->getComm();
    if (communicator->getSize() > 1)
        Teuchos::reduceAll(*communicator, Teuchos::REDUCE_MAX, static_cast<int>(local_state.size()),
            local_state.data(), global_state.data());
    report_scalar_transport_discretization_state(global_state, context);
}

/** @brief Return whether every rank supplied the same scalar value. */
template<class MeshType, class Scalar>
bool scalar_transport_value_agrees(const MeshType& mesh, Scalar value)
{
    const std::array<Scalar, 2> local_values{value, -value};
    auto global_values = local_values;
    const auto communicator = mesh.owned_cell_map()->getComm();
    if (communicator->getSize() > 1)
    {
        Teuchos::reduceAll(*communicator, Teuchos::REDUCE_MAX,
            static_cast<int>(local_values.size()), local_values.data(),
            global_values.data());
    }
    return global_values[0] == -global_values[1];
}

/**
 * @brief Reconstruct and locally bound a linear-upwind face value.
 *
 * The unlimited value is extrapolated from the upwind cell center and then
 * clipped to the interval spanned by the two adjacent lagged cell values.
 */
template<class Scalar, class Vec>
Scalar bounded_linear_upwind_face_value(
    Scalar upwind_value, Scalar downwind_value, const Vec& upwind_gradient, const Vec& upwind_to_face)
{
    const auto unlimited = upwind_value + upwind_gradient.dot(upwind_to_face);
    return std::clamp(unlimited, std::min(upwind_value, downwind_value), std::max(upwind_value, downwind_value));
}

/** @brief Move a deferred convective face correction to the RHS. */
template<class Scalar>
constexpr Scalar deferred_convection_rhs_correction(
    Scalar outward_flux, Scalar upwind_weight, Scalar upwind_value, Scalar reconstructed_face_value) noexcept
{
    return -outward_flux * upwind_weight * (reconstructed_face_value - upwind_value);
}

} // namespace detail
} // namespace SimpleFluid::FVM
