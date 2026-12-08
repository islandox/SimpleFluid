/** @file EqmomCaloricRangeError.hh
 * @brief Private range failure used during sectional pressure and temperature searches.
 */
#pragma once

#include "utils/export_helper.hh"
#include <stdexcept>

namespace SimpleFluid::Reacting
{
class SIMPLEFLUID_SOLVERS_LOCAL EqmomCaloricRangeError : public std::domain_error
{
public:
    using std::domain_error::domain_error;
};
} // namespace SimpleFluid::Reacting
