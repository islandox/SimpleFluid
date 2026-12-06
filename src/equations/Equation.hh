/**
 * @file Equation.hh
 * @author islandox(59904740+islandox@users.noreply.github.com)
 * @brief Composable description of a finite-volume equation.
 * @version 0.1
 * @date 2026-06-21
 *
 * @copyright Copyright (c) 2026
 *
 */

#pragma once

#include "FVM/EquationOperators.hh"
#include "dataclass/BoundaryConditions.hh"
#include "dataclass/typedefs.hh"
#include "fields/FieldConcepts.hh"

#include <concepts>
#include <cstddef>
#include <functional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace SimpleFluid
{

/**
 * @brief Composable finite-volume equation for a cell-centered unknown.
 *
 * Terms are collected independently on the left- and right-hand sides.
 * Gradient and divergence terms are reserved for coupled block assembly.
 *
 * @tparam StoredField Scalar or vector cell field storage type.
 * @tparam Pack Tpetra type pack used by the field and equation terms.
 */
template<SimpleFluid::FieldType StoredField, TpetraTypePack Pack = DefaultTpetraTypes>
class Equation
{
public:
    using field_type = StoredField;
    using value_traits = typename field_type::value_traits;
    using scalar_type = typename Pack::scalar_type;
    using operator_type = FVM::OperatorVariant<Pack>;
    using boundary_type_provider =
        std::function<BoundaryConditionType(int)>;
    using boundary_value_provider =
        std::function<scalar_type(int, size_t, size_t)>;

    static_assert(std::is_same_v<
                      typename field_type::location_type,
                      CellLocation>,
                  "Generic Equation currently supports cell unknowns.");

    /**
     * @brief Construct an equation with homogeneous Neumann boundaries.
     * @param unknown Non-null field updated by the assembled equation.
     * @throws std::invalid_argument If @p unknown is null.
     */
    explicit Equation(SP<field_type> unknown)
        : d_unknown(require_unknown(std::move(unknown))),
          d_boundary_type(
              [](int)
              {
                  return BoundaryConditionType::Neumann;
              }),
          d_boundary_value(
              [](int, size_t, size_t)
              {
                  return scalar_type{};
              })
    {
    }

    const std::string& name() const noexcept
    {
        return d_unknown->name();
    }

    field_type& unknown() noexcept { return *d_unknown; }
    const field_type& unknown() const noexcept { return *d_unknown; }
    SP<field_type> unknown_ptr() const noexcept { return d_unknown; }

    /**
     * @brief Add and validate an implicit operator term.
     * @return This equation for fluent construction.
     */
    Equation& add_lhs(operator_type term)
    {
        FVM::validate_operator(term, value_traits::components);
        d_lhs.push_back(std::move(term));
        return *this;
    }

    template<FVM::EquationTermType<Pack> Term>
        requires (!std::same_as<std::remove_cvref_t<Term>, operator_type>)
    Equation& add_lhs(Term&& term)
    {
        return add_lhs(operator_type(std::forward<Term>(term)));
    }

    /**
     * @brief Add and validate an explicit source-side operator term.
     * @return This equation for fluent construction.
     */
    Equation& add_rhs(operator_type term)
    {
        FVM::validate_operator(term, value_traits::components);
        d_rhs.push_back(std::move(term));
        return *this;
    }

    template<FVM::EquationTermType<Pack> Term>
        requires (!std::same_as<std::remove_cvref_t<Term>, operator_type>)
    Equation& add_rhs(Term&& term)
    {
        return add_rhs(operator_type(std::forward<Term>(term)));
    }

    const std::vector<operator_type>& lhs_terms() const noexcept
    {
        return d_lhs;
    }

    const std::vector<operator_type>& rhs_terms() const noexcept
    {
        return d_rhs;
    }

    /**
     * @brief Set callbacks used to assemble boundary contributions.
     *
     * The value provider receives batch ID, in-batch face index, and component
     * index.
     *
     * @throws std::invalid_argument If either provider is empty.
     */
    Equation& set_boundary_providers(
        boundary_type_provider type_provider,
        boundary_value_provider value_provider)
    {
        if (!type_provider || !value_provider)
        {
            throw std::invalid_argument(
                "Equation boundary providers must be callable.");
        }
        d_boundary_type = std::move(type_provider);
        d_boundary_value = std::move(value_provider);
        return *this;
    }

    const boundary_type_provider& boundary_types() const noexcept { return d_boundary_type; }
    const boundary_value_provider& boundary_values() const noexcept { return d_boundary_value; }

private:
    static SP<field_type> require_unknown(SP<field_type> unknown)
    {
        if (!unknown)
        {
            throw std::invalid_argument(
                "Equation requires a non-null unknown field.");
        }
        return unknown;
    }

    SP<field_type> d_unknown;
    std::vector<operator_type> d_lhs;
    std::vector<operator_type> d_rhs;
    boundary_type_provider d_boundary_type;
    boundary_value_provider d_boundary_value;
};

} // namespace SimpleFluid
